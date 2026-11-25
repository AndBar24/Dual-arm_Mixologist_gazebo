#!/usr/bin/env python3
"""
Task 2 in Gazebo: presa bimanuale, sollevamento e shaking con controllo a dinamica inversa (CTC).

Sequenza:
  0) (solo se serve) rientro dalla posa misurata alla posa di riposo q^(0)          [quintico, 3 s]
  1) attesa a riposo                                                                [1 s]
  2) PRESA: i due bracci raggiungono i punti di presa p_S -/+ r_s e_y; la posa finale e'
     quella del CLIK+DLS+spazio nullo di task2.py, raggiunta con un quintico di giunto [3 s]
  3) chiusura della presa (attesa)                                                  [0.5 s]
  4) SOLLEVAMENTO dello shaker, quintico verticale 0 -> 0.55 m                      [1 s]
  5) SHAKING sinusoidale lungo la diagonale xz, A = 0.05 m, f = 2 Hz                [4 s]
  6) ABBASSAMENTO dello shaker sul bancone, quintico verticale 0.55 -> 0 m          [1 s]
  7) rilascio (attesa); da qui lo shaker resta appoggiato sul bancone              [0.5 s]
  8) RIENTRO dei due bracci alla posa di riposo q^(0), quintico di giunto          [3 s]
  9) attesa finale

Riferimenti di giunto per 4) e 5): CLIK con feedforward della velocita' dello shaker (eq. clik_ff),
integrato offline a dt = 5 ms; q_d, qd_d, qdd_d sono poi inseguiti da un CTC centralizzato per ciascun braccio.

Lo shaker e' un oggetto cinematico (solo visivo): la presa e' ideale, come nel modello. La sua posa viene
aggiornata a ~50 Hz tramite il servizio /world/empty/set_pose, a partire dalle pose MISURATE delle mani.

Il modello dinamico (B, C, g, Fv) usa i parametri scritti nell'xacro, compreso il carico di M_PAYLOAD
al TCP di ciascun braccio (xacro: argomento payload, lo stesso valore usato nel launch).
"""
import csv
import os

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from controller_manager_msgs.srv import SwitchController
from geometry_msgs.msg import Pose
from rclpy.node import Node
from ros_gz_interfaces.msg import Entity
from ros_gz_interfaces.srv import SetEntityPose
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

# ----------------------------------------------------------------------------
# Geometria e parametri dinamici (devono coincidere con l'xacro)
# ----------------------------------------------------------------------------
D = np.array([0.10, 0.0, 0.35, 0.0, 0.35, 0.0, 0.15])
ALPHA = np.array([-np.pi/2, np.pi/2, -np.pi/2, np.pi/2, -np.pi/2, np.pi/2, 0.0])
Y_OFFSET, Z_OFFSET = 0.55, 0.07         # interasse dei bracci 2*Y_OFFSET = 1.10 m (xacro: y_offset)
Z_B = 0.90               # quota della terna b nel mondo Gazebo (xacro: base_height)

MASS = np.array([1.2, 0.6, 1.8, 0.6, 1.2, 0.4, 0.5])
RAD = np.array([0.04, 0.04, 0.04, 0.04, 0.04, 0.04, 0.03])
IS_SPHERE = np.array([False, True, False, True, False, True, False])
F_V = 0.05
G0 = np.array([0.0, 0.0, -9.81])
TAU_MAX = 50.0

M_SHAKER = 0.6                # shaker pieno [kg]
M_PAYLOAD = M_SHAKER/2.0        # carico per braccio (xacro: payload), presa simmetrica

Q_REST_R = np.array([np.pi/2, -np.pi/10, 0, -np.pi/1.7, 0, -np.pi/4, 0])
Q_REST_L = np.array([-np.pi/2, -np.pi/10, 0, -np.pi/1.7, 0, -np.pi/4, 0])
T_0_R = np.eye(4); T_0_R[:3, 3] = [0, -Y_OFFSET, Z_OFFSET]
T_0_L = np.eye(4); T_0_L[:3, 3] = [0, +Y_OFFSET, Z_OFFSET]

# ----------------------------------------------------------------------------
# Task 2 (identici a task2.py)
# ----------------------------------------------------------------------------
R_S = 0.04                               # raggio dello shaker
P_S = np.array([0.30, 0.0, 0.0])         # centro di presa
K_GAIN = np.diag([25, 25, 25, 8, 8, 8])
K_DLS, K_N = 0.03, 0.5
DT_CLIK, N_MAX = 0.05, 500
TOL_P = TOL_O = 5e-3

Z_LIFT, T_LIFT = 0.55, 1.0
A_S, F_S, T_SHAKE = 0.05, 2.0, 4.0
SHAKE_ANGLE = np.radians(70.0)
U_SHAKE = np.array([np.cos(SHAKE_ANGLE), 0.0, np.sin(SHAKE_ANGLE)])

P_LIFT = P_S + np.array([0.0, 0.0, Z_LIFT])
DT_TRACK = 0.005

# Raccordi (assenti in task2.py): evitano salti di velocita' di riferimento, che nel CTC diventerebbero
# picchi di accelerazione e coppia. Con SHAKE_RAMP = 0 e KN_RAMP = 0 si ritrova il comportamento di task2.py.
SHAKE_RAMP = 0.25        # inviluppo quintico di ampiezza all'inizio e alla fine dello shaking [s]
KN_RAMP = 0.5            # il termine di spazio nullo e' attivato/disattivato in modo graduale [s]

# Separazione reciproca tra i link dei due bracci nello spazio nullo
PAIR_CLEAR_MIN = 0.09    # distanza minima desiderata tra i link dei due bracci [m]
PAIR_REP_GAIN = 0.8      # guadagno di allontanamento nello spazio nullo

# Bancone: il braccio non deve mai intersecare il piano (z = Z_TABLE nella terna b; xacro: table_top_z)
Z_TABLE = -0.05
TABLE_MARGIN = 0.015     # margine minimo desiderato sopra il piano del bancone [m]
CLEAR_WARN = 0.005       # sotto questa distanza (superficie dei link - piano) si segnala un avviso [m]

# Orientamento di presa: l'asse di scorrimento delle dita s e' ORIZZONTALE (lungo x), cosi' le dita si chiudono
# di lato sul cilindro e n = s x a e' verticale. Con s verticale la configurazione di presa del braccio
# destro (gomito sotto il piano) attraversa il bancone.
S_DES = {'L': np.array([-1.0, 0.0, 0.0]), 'R': np.array([1.0, 0.0, 0.0])}
CONTROLLERS = ['right_arm_effort_controller', 'left_arm_effort_controller']

# CTC: wn = 20 rad/s, zeta = 1
KP, KD = 400.0, 40.0

T_INIT, T_HOLD, T_REACH, T_GRASP, T_END = 3.0, 1.0, 3.0, 0.5, 1.5
T_LOWER, T_RELEASE, T_HOME = 1.0, 0.5, 3.0   # abbassamento shaker, rilascio, rientro finale a riposo [s]
DT_CTRL = 0.005          # periodo di controllo (200 Hz)
SHAKER_PERIOD = 0.02     # aggiornamento della posa dello shaker (50 Hz)
WORLD = 'empty'
SHAKER_RESET_TIMEOUT = 10.0   # max attesa per il reset dello shaker a inizio task [s]
LOG_PATH = os.path.expanduser('~/task2_gazebo_log.csv')

PHASES = ["rientro a riposo", "attesa", "presa", "chiusura presa", "sollevamento", "shaking",
          "abbassamento", "rilascio", "rientro finale", "fine"]


# ----------------------------------------------------------------------------
# Cinematica (identica a task2.py)
# ----------------------------------------------------------------------------
def dh_matrix(a, alpha, d, theta):
    return np.array([
        [np.cos(theta), -np.sin(theta)*np.cos(alpha),  np.sin(theta)*np.sin(alpha), a*np.cos(theta)],
        [np.sin(theta),  np.cos(theta)*np.cos(alpha), -np.cos(theta)*np.sin(alpha), a*np.sin(theta)],
        [0,              np.sin(alpha),                np.cos(alpha),               d],
        [0, 0, 0, 1]])


def compute_kinematics(q, T_base):
    frames = [T_base]
    T = T_base
    for i in range(7):
        T = T @ dh_matrix(0.0, ALPHA[i], D[i], q[i])
        frames.append(T)
    return frames


def compute_jacobian(frames):
    J = np.zeros((6, 7))
    p_e = frames[-1][:3, 3]
    for i in range(7):
        z, p = frames[i][:3, 2], frames[i][:3, 3]
        J[:3, i] = np.cross(z, p_e - p)
        J[3:, i] = z
    return J


def orientation_error(R_e, R_d):
    return 0.5*(np.cross(R_e[:, 0], R_d[:, 0]) + np.cross(R_e[:, 1], R_d[:, 1])
                + np.cross(R_e[:, 2], R_d[:, 2]))


def _segment_clearance_samples(fr):
    """Restituisce (clearance, punto_campione, n_giunti) considerando estremi e punto medio di ogni link."""
    best = (float('inf'), None, 0)
    alphas = (0.0, 0.5, 1.0)
    for i in range(7):
        p0 = fr[i][:3, 3]
        p1 = fr[i + 1][:3, 3]
        for a in alphas:
            pt = (1.0 - a)*p0 + a*p1
            cl = (pt[2] - RAD[i]) - Z_TABLE
            if cl < best[0]:
                n_j = i if a == 0.0 else (i + 1)
                best = (cl, pt, n_j)
    return best


def table_clearance(q, T_base):
    """Minima distanza (superficie dei link - piano del bancone), includendo punti intermedi dei link."""
    fr = compute_kinematics(q, T_base)
    return _segment_clearance_samples(fr)[0]


def _lowest_link_jacobian_z(q, T_base):
    """Restituisce (clearance, J_z_low) per il punto del segmento piu' vicino al piano."""
    fr = compute_kinematics(q, T_base)
    best_cl, best_p, best_n = _segment_clearance_samples(fr)
    J_z = np.zeros(7)
    for j in range(best_n):
        z_j = fr[j][:3, 2]
        p_j = fr[j][:3, 3]
        J_z[j] = np.cross(z_j, best_p - p_j)[2]
    return best_cl, J_z


def _lift_above_table(q, T_base, margin=TABLE_MARGIN, steps=5):
    """Applica piccoli aggiustamenti di giunto lungo J_z per mantenere la clearance >= margin."""
    q_adj = q.copy()
    for _ in range(steps):
        cl_now, J_z = _lowest_link_jacobian_z(q_adj, T_base)
        if cl_now >= margin:
            break
        dz_needed = (margin - cl_now) * 0.55
        denom = float(np.dot(J_z, J_z)) + 1e-4
        q_adj = q_adj + (J_z / denom) * dz_needed
    return q_adj


def _arm_sample_points(frames):
    pts = []
    for i in range(7):
        p0, p1 = frames[i][:3, 3], frames[i + 1][:3, 3]
        for a in (0.0, 0.5, 1.0):
            pts.append(((1.0 - a)*p0 + a*p1, i, a))
    return pts


def _closest_pair_repulsion(q_self, T_self, q_other, T_other):
    """Restituisce un vettore di spinta (7,) per allontanare q_self da q_other se troppo vicini."""
    if q_other is None:
        return np.zeros(7)
    fr_s = compute_kinematics(q_self, T_self)
    fr_o = compute_kinematics(q_other, T_other)
    pts_s = _arm_sample_points(fr_s)
    pts_o = _arm_sample_points(fr_o)

    best_d = float('inf')
    best_ps = best_po = None
    best_nj = 0
    for ps, i_s, a_s in pts_s:
        for po, _, _ in pts_o:
            d = float(np.linalg.norm(ps - po)) - (RAD[i_s] + 0.03)
            if d < best_d:
                best_d = d
                best_ps, best_po = ps, po
                best_nj = i_s if a_s == 0.0 else (i_s + 1)

    if best_d >= PAIR_CLEAR_MIN or best_ps is None:
        return np.zeros(7)

    diff = best_ps - best_po
    norm = float(np.linalg.norm(diff))
    if norm < 1e-6:
        diff = np.array([0.0, 1.0 if T_self[1, 3] >= 0 else -1.0, 0.0])
        norm = 1.0
    direction = diff / norm
    strength = PAIR_REP_GAIN * ((PAIR_CLEAR_MIN - best_d) / PAIR_CLEAR_MIN)

    J_p = np.zeros((3, 7))
    for j in range(best_nj):
        z_j = fr_s[j][:3, 2]
        p_j = fr_s[j][:3, 3]
        J_p[:, j] = np.cross(z_j, best_ps - p_j)
    return J_p.T @ (strength * direction)


def clik_step(q, q0_ref, T_base, p_des, R_des, v_ff, dt, kn, q_null_extra=None):
    """Un passo di CLIK con DLS, proiezione nel nullo e feedforward di velocita'."""
    frames = compute_kinematics(q, T_base)
    T_e = frames[-1]
    e_p = p_des - T_e[:3, 3]
    e_o = orientation_error(T_e[:3, :3], R_des)
    J = compute_jacobian(frames)
    J_dls = J.T @ np.linalg.inv(J @ J.T + K_DLS**2*np.eye(6))
    null_vec = kn*(q0_ref - q)
    if q_null_extra is not None:
        null_vec = null_vec + q_null_extra
    q_dot = J_dls @ (v_ff + K_GAIN @ np.concatenate((e_p, e_o))) \
        + (np.eye(7) - J_dls @ J) @ null_vec
    return q + q_dot*dt, q_dot, np.linalg.norm(e_p), np.linalg.norm(e_o)


def quintic(tau):
    tau = float(np.clip(tau, 0.0, 1.0))
    s = 10*tau**3 - 15*tau**4 + 6*tau**5
    ds = 30*tau**2 - 60*tau**3 + 30*tau**4
    dds = 60*tau - 180*tau**2 + 120*tau**3
    return s, ds, dds


def rot_to_quat(R):
    """Matrice di rotazione -> quaternione (x, y, z, w)."""
    tr = np.trace(R)
    if tr > 0:
        s = 2*np.sqrt(tr + 1.0)
        return np.array([(R[2, 1]-R[1, 2])/s, (R[0, 2]-R[2, 0])/s, (R[1, 0]-R[0, 1])/s, 0.25*s])
    i = int(np.argmax(np.diag(R)))
    j, k = (i+1) % 3, (i+2) % 3
    s = 2*np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k])
    q = np.zeros(4)
    q[i] = 0.25*s
    q[j] = (R[j, i] + R[i, j])/s
    q[k] = (R[k, i] + R[i, k])/s
    q[3] = (R[k, j] - R[j, k])/s
    return q


# ----------------------------------------------------------------------------
# Riferimento: moto dello shaker e pose di presa
# ----------------------------------------------------------------------------
def shaker_motion(t):
    """Posizione e velocita' della terna oggetto {S}, t = tempo dall'inizio del sollevamento (orientamento costante)."""
    if t <= T_LIFT:
        s, ds, _ = quintic(t/T_LIFT)
        return P_S + np.array([0, 0, Z_LIFT*s]), np.array([0, 0, Z_LIFT*ds/T_LIFT])
    tp = min(t - T_LIFT, T_SHAKE)
    w = 2*np.pi*F_S
    if SHAKE_RAMP > 0:
        s_in, ds_in, _ = quintic(tp/SHAKE_RAMP)
        s_out, ds_out, _ = quintic((T_SHAKE - tp)/SHAKE_RAMP)
        env, denv = s_in*s_out, (ds_in*s_out - s_in*ds_out)/SHAKE_RAMP
    else:
        env, denv = 1.0, 0.0
    p = P_LIFT + A_S*env*np.sin(w*tp)*U_SHAKE
    v = A_S*(denv*np.sin(w*tp) + env*w*np.cos(w*tp))*U_SHAKE
    return p, v


def lower_motion(t):
    """Posizione e velocita' di {S} durante l'abbassamento (t dall'inizio dell'abbassamento): P_LIFT -> P_S."""
    s, ds, _ = quintic(t/T_LOWER)
    dp = P_S - P_LIFT
    return P_LIFT + s*dp, ds/T_LOWER*dp


def solve_grasp(q0, T_base, p_des, R_des):
    """CLIK+DLS+nullo da riposo alla posa di presa con protezione dal piano del bancone."""
    q = q0.copy()
    for it in range(N_MAX):
        q_next, _, ep, eo = clik_step(q, q0, T_base, p_des, R_des, np.zeros(6), DT_CLIK, K_N)
        if table_clearance(q_next, T_base) < TABLE_MARGIN:
            q_next, _, ep, eo = clik_step(q, q0, T_base, p_des, R_des, np.zeros(6), DT_CLIK, 0.0)
            q_next = _lift_above_table(q_next, T_base, margin=TABLE_MARGIN, steps=5)
            fr_n = compute_kinematics(q_next, T_base)[-1]
            ep = float(np.linalg.norm(p_des - fr_n[:3, 3]))
            eo = float(np.linalg.norm(orientation_error(fr_n[:3, :3], R_des)))
        q = q_next
        if ep < TOL_P and eo < TOL_O and table_clearance(q, T_base) >= TABLE_MARGIN:
            return q, it + 1, ep, eo
    q = _lift_above_table(q, T_base, margin=TABLE_MARGIN, steps=5)
    fr_f = compute_kinematics(q, T_base)[-1]
    ep = float(np.linalg.norm(p_des - fr_f[:3, 3]))
    eo = float(np.linalg.norm(orientation_error(fr_f[:3, :3], R_des)))
    return q, N_MAX, ep, eo


class Reference:
    """q_d, qd_d, qdd_d dei due bracci in funzione del tempo."""

    ARMS = ('L', 'R')

    def __init__(self, q_meas, logger=None):
        self.T_base = {'L': T_0_L, 'R': T_0_R}
        self.q_rest = {'L': Q_REST_L, 'R': Q_REST_R}
        self.q_init = {k: q_meas[k].copy() for k in self.ARMS}
        far = max(np.linalg.norm(q_meas[k] - self.q_rest[k]) for k in self.ARMS) > 0.05
        self.T0 = T_INIT if far else 0.0

        # --- presa (CLIK+DLS+nullo+bancone, poi quintico di giunto) ---
        a_des = {'L': np.array([0.0, -1.0, 0.0]), 'R': np.array([0.0, 1.0, 0.0])}
        p_grasp = {'L': P_S + np.array([0, R_S, 0]), 'R': P_S + np.array([0, -R_S, 0])}
        self.q_grasp, self.grasp_info = {}, {}
        for k in self.ARMS:
            s_vec = S_DES[k]
            R_des = np.column_stack((np.cross(s_vec, a_des[k]), s_vec, a_des[k]))
            q, it, ep, eo = solve_grasp(self.q_rest[k], self.T_base[k], p_grasp[k], R_des)
            # il CLIK non conosce i limiti di giunto e puo' accumulare giri completi: la posa non cambia
            # riportando gli angoli in (-pi, pi], e cosi' restano dentro i limiti (+-3.10 rad) dell'xacro
            q = (q + np.pi) % (2*np.pi) - np.pi
            self.q_grasp[k], self.grasp_info[k] = q, (it, ep, eo)
            if logger:
                deg = (np.degrees(q) + 180) % 360 - 180
                logger(f"presa {k}: {it} iterazioni, |e_p|={ep:.2e} m, |e_o|={eo:.2e}, "
                       f"q = {np.round(deg, 2).tolist()} deg")

        # --- trasformazioni di presa (costanti) ---
        T_S0 = np.eye(4); T_S0[:3, 3] = P_S
        self.T_h = {}
        for k in self.ARMS:
            T_e = compute_kinematics(self.q_grasp[k], self.T_base[k])[-1]
            self.T_h[k] = np.linalg.inv(T_S0) @ T_e
        self.d0 = np.linalg.norm(self.T_h['L'][:3, 3] - self.T_h['R'][:3, 3])

        # --- riferimento di sollevamento + shaking + abbassamento (CLIK con feedforward, offline) ---
        self._build_tracking()

        # --- linea del tempo ---
        self.t_a = self.T0
        self.t_b = self.t_a + T_HOLD
        self.t_c = self.t_b + T_REACH
        self.t_d = self.t_c + T_GRASP          # inizio sollevamento
        self.t_e = self.t_d + T_LIFT           # inizio shaking
        self.t_f = self.t_e + T_SHAKE          # fine shaking / inizio abbassamento
        self.t_g = self.t_f + T_LOWER          # shaker sul bancone: rilascio
        self.t_h = self.t_g + T_RELEASE        # inizio rientro a riposo
        self.t_i = self.t_h + T_HOME
        self.t_stop = self.t_i + T_END

        # --- verifica: distanza minima dal bancone lungo tutto il riferimento ---
        if logger:
            ts = np.arange(self.t_a, self.t_stop, 0.01)
            for k in self.ARMS:
                cl = [table_clearance(self(t)[k][0], self.T_base[k]) for t in ts]
                idx = int(np.argmin(cl))
                msg = (f"distanza minima braccio {k} - bancone: {cl[idx]*100:.2f} cm "
                       f"a t = {ts[idx]:.2f} s (fase: {PHASES[self.phase_id(ts[idx])]})")
                logger(msg if cl[idx] >= CLEAR_WARN else "ATTENZIONE: " + msg + " -> rischio di intersezione")

    def _integrate(self, k, q0, T_tot, motion, other_q_seq=None):
        """CLIK con feedforward lungo motion(t) -> (p_S, v_S), offline a DT_TRACK; restituisce q, qd, qdd campionati."""
        n = int(round(T_tot/DT_TRACK))
        q = q0.copy()
        Q, QD = [], []
        other_arm = 'R' if k == 'L' else 'L'
        for i in range(n + 1):
            t = i*DT_TRACK
            p_S, v_S = motion(t)
            T_S = np.eye(4); T_S[:3, 3] = p_S
            T_des = T_S @ self.T_h[k]
            if KN_RAMP > 0:
                kn = K_N*quintic(t/KN_RAMP)[0]*quintic((T_tot - t)/KN_RAMP)[0]
            else:
                kn = K_N
            q_other = other_q_seq[min(i, len(other_q_seq) - 1)] if other_q_seq is not None else None
            q_rep = _closest_pair_repulsion(q, self.T_base[k], q_other, self.T_base[other_arm])
            q_new, q_dot, _, _ = clik_step(q, self.q_rest[k], self.T_base[k], T_des[:3, 3],
                                           T_des[:3, :3], np.concatenate((v_S, np.zeros(3))),
                                           DT_TRACK, kn, q_null_extra=q_rep)

            if table_clearance(q_new, self.T_base[k]) < TABLE_MARGIN:
                q_try, qd_try, _, _ = clik_step(
                    q, self.q_rest[k], self.T_base[k], T_des[:3, 3],
                    T_des[:3, :3], np.concatenate((v_S, np.zeros(3))),
                    DT_TRACK, 0.0, q_null_extra=q_rep)
                q_new, q_dot = q_try, qd_try

            if table_clearance(q_new, self.T_base[k]) < TABLE_MARGIN:
                q_new = _lift_above_table(q_new, self.T_base[k], margin=TABLE_MARGIN, steps=5)
                q_dot = (q_new - q) / DT_TRACK

            Q.append(q.copy()); QD.append(q_dot)
            q = q_new
        Q, QD = np.array(Q), np.array(QD)
        QDD = np.gradient(QD, DT_TRACK, axis=0)
        w = 5                                                   # media mobile su 5 campioni (25 ms)
        ker = np.ones(w)/w
        QDD = np.column_stack([np.convolve(np.pad(QDD[:, j], w//2, mode='edge'), ker, mode='valid')
                               for j in range(7)])
        return Q, QD, QDD

    def _build_tracking(self):
        self.q_trk, self.qd_trk, self.qdd_trk = {}, {}, {}
        self.q_low, self.qd_low, self.qdd_low = {}, {}, {}

        Q_r, QD_r, QDD_r = self._integrate('R', self.q_grasp['R'], T_LIFT + T_SHAKE, shaker_motion)
        Q_l, QD_l, QDD_l = self._integrate('L', self.q_grasp['L'], T_LIFT + T_SHAKE, shaker_motion, other_q_seq=Q_r)
        self.q_trk['R'], self.qd_trk['R'], self.qdd_trk['R'] = Q_r, QD_r, QDD_r
        self.q_trk['L'], self.qd_trk['L'], self.qdd_trk['L'] = Q_l, QD_l, QDD_l

        Q_lr, QD_lr, QDD_lr = self._integrate('R', self.q_trk['R'][-1], T_LOWER, lower_motion)
        Q_ll, QD_ll, QDD_ll = self._integrate('L', self.q_trk['L'][-1], T_LOWER, lower_motion, other_q_seq=Q_lr)
        self.q_low['R'], self.qd_low['R'], self.qdd_low['R'] = Q_lr, QD_lr, QDD_lr
        self.q_low['L'], self.qd_low['L'], self.qdd_low['L'] = Q_ll, QD_ll, QDD_ll

    def phase_id(self, t):
        if t < self.t_a: return 0
        if t < self.t_b: return 1
        if t < self.t_c: return 2
        if t < self.t_d: return 3
        if t < self.t_e: return 4
        if t < self.t_f: return 5
        if t < self.t_g: return 6
        if t < self.t_h: return 7
        if t < self.t_i: return 8
        return 9

    def shaker_ref(self, t):
        """Posizione di riferimento di {S} nella terna b."""
        if t < self.t_d:
            return P_S.copy()
        if t < self.t_f:
            return shaker_motion(t - self.t_d)[0]
        if t < self.t_g:
            return lower_motion(t - self.t_f)[0]
        return P_S.copy()

    def __call__(self, t):
        out = {}
        z = np.zeros(7)
        ph = self.phase_id(t)
        for k in self.ARMS:
            q_rest, q_g = self.q_rest[k], self.q_grasp[k]
            if ph == 0:                                           # rientro
                s, ds, dds = quintic(t/self.T0)
                dq = q_rest - self.q_init[k]
                out[k] = (self.q_init[k] + s*dq, ds/self.T0*dq, dds/self.T0**2*dq)
            elif ph == 1:                                         # attesa a riposo
                out[k] = (q_rest.copy(), z, z)
            elif ph == 2:                                         # raggiungimento della presa
                s, ds, dds = quintic((t - self.t_b)/T_REACH)
                dq = q_g - q_rest
                out[k] = (q_rest + s*dq, ds/T_REACH*dq, dds/T_REACH**2*dq)
            elif ph == 3:                                         # chiusura presa
                out[k] = (q_g.copy(), z, z)
            elif ph in (4, 5):                                    # sollevamento e shaking
                x = (t - self.t_d)/DT_TRACK
                i = min(int(x), len(self.q_trk[k]) - 2)
                f = min(x - i, 1.0)
                lerp = lambda A: A[i] + f*(A[i + 1] - A[i])
                out[k] = (lerp(self.q_trk[k]), lerp(self.qd_trk[k]), lerp(self.qdd_trk[k]))
            elif ph == 6:                                         # abbassamento dello shaker
                x = (t - self.t_f)/DT_TRACK
                i = min(int(x), len(self.q_low[k]) - 2)
                f = min(x - i, 1.0)
                lerp = lambda A: A[i] + f*(A[i + 1] - A[i])
                out[k] = (lerp(self.q_low[k]), lerp(self.qd_low[k]), lerp(self.qdd_low[k]))
            elif ph == 7:                                         # rilascio
                out[k] = (self.q_low[k][-1].copy(), z, z)
            elif ph == 8:                                         # rientro a riposo
                s, ds, dds = quintic((t - self.t_h)/T_HOME)
                dq = q_rest - self.q_low[k][-1]
                out[k] = (self.q_low[k][-1] + s*dq, ds/T_HOME*dq, dds/T_HOME**2*dq)
            else:                                                 # fine: braccia a riposo
                out[k] = (q_rest.copy(), z, z)
        return out


# ----------------------------------------------------------------------------
# Dinamica del singolo braccio (Lagrange, calcolo batch per le differenze finite di dB/dq)
# ----------------------------------------------------------------------------
class ArmDynamics:
    def __init__(self, T_base, m_payload=0.0):
        self.T_base = T_base
        self.m_pl = m_payload
        self.Izz = np.where(IS_SPHERE, 0.4*MASS*RAD**2, 0.5*MASS*RAD**2)
        self.Ixx = np.where(IS_SPHERE, 0.4*MASS*RAD**2, MASS*(3*RAD**2 + D**2)/12.0)

    def _frames(self, Q):
        m = Q.shape[0]
        T = np.broadcast_to(self.T_base, (m, 4, 4)).copy()
        Z = np.empty((m, 8, 3)); P = np.empty((m, 8, 3))
        Z[:, 0], P[:, 0] = T[:, :3, 2], T[:, :3, 3]
        for i in range(7):
            c, s = np.cos(Q[:, i]), np.sin(Q[:, i])
            ca, sa = np.cos(ALPHA[i]), np.sin(ALPHA[i])
            A = np.zeros((m, 4, 4))
            A[:, 0, 0] = c;  A[:, 0, 1] = -s*ca; A[:, 0, 2] = s*sa
            A[:, 1, 0] = s;  A[:, 1, 1] = c*ca;  A[:, 1, 2] = -c*sa
            A[:, 2, 1] = sa; A[:, 2, 2] = ca;    A[:, 2, 3] = D[i]
            A[:, 3, 3] = 1.0
            T = T @ A
            Z[:, i + 1], P[:, i + 1] = T[:, :3, 2], T[:, :3, 3]
        return Z, P

    def _batch(self, Q):
        """Matrice di inerzia e gravita' per un insieme di configurazioni Q (m x 7)."""
        Z, P = self._frames(Q)
        m = Q.shape[0]
        B = np.zeros((m, 7, 7)); g = np.zeros((m, 7))
        I3 = np.eye(3)
        for i in range(7):
            n = i + 1
            p_c = P[:, i] + Z[:, i]*D[i]/2.0
            Jp = np.zeros((m, 3, 7)); Jo = np.zeros((m, 3, 7))
            Jp[:, :, :n] = np.cross(Z[:, :n], p_c[:, None, :] - P[:, :n]).transpose(0, 2, 1)
            Jo[:, :, :n] = Z[:, :n].transpose(0, 2, 1)
            zz = Z[:, i, :, None]*Z[:, i, None, :]
            I_w = self.Izz[i]*zz + self.Ixx[i]*(I3 - zz)
            B += MASS[i]*Jp.transpose(0, 2, 1) @ Jp + Jo.transpose(0, 2, 1) @ I_w @ Jo
            g += -MASS[i]*np.einsum('k,mkj->mj', G0, Jp)
        if self.m_pl > 0:                                        # massa concentrata al TCP
            Jp = np.cross(Z[:, :7], P[:, 7][:, None, :] - P[:, :7]).transpose(0, 2, 1)
            B += self.m_pl*Jp.transpose(0, 2, 1) @ Jp
            g += -self.m_pl*np.einsum('k,mkj->mj', G0, Jp)
        return B, g

    def nonlinear(self, q, qd):
        """B(q) e n = C(q,qd) qd + Fv qd + g(q), con C dai simboli di Christoffel."""
        eps = 1e-6
        B_all, g_all = self._batch(np.vstack([q, q + eps*np.eye(7)]))
        B, g = B_all[0], g_all[0]
        dB = (B_all[1:] - B)/eps                                  # dB[k] = dB/dq_k
        c = 0.5*(np.einsum('kij->ijk', dB) + np.einsum('jik->ijk', dB) - dB)
        Cqd = np.einsum('ijk,j,k->i', c, qd, qd)
        return B, Cqd + F_V*qd + g


# ----------------------------------------------------------------------------
# Nodo ROS 2
# ----------------------------------------------------------------------------
class CTCTask2Node(Node):
    def __init__(self):
        super().__init__('ctc_task2_node')
        self.pub = {
            'R': self.create_publisher(Float64MultiArray, '/right_arm_effort_controller/commands', 10),
            'L': self.create_publisher(Float64MultiArray, '/left_arm_effort_controller/commands', 10)}
        self.create_subscription(JointState, '/joint_states', self.state_callback, 10)
        self.cli = self.create_client(SetEntityPose, f'/world/{WORLD}/set_pose')
        self.warned_srv = False
        self.switch_cli = self.create_client(SwitchController, '/controller_manager/switch_controller')
        self.sw_future, self.sw_t, self.warned_switch, self.active = None, 0.0, False, False
        self.pending = None
        self.last_shaker = None
        self.shaker_ok, self.reset_future, self.reset_sent, self.reset_t0 = False, None, 0.0, None

        self.dyn = {'R': ArmDynamics(T_0_R, M_PAYLOAD), 'L': ArmDynamics(T_0_L, M_PAYLOAD)}
        self.names = {k: [f"{k}_joint_{i}" for i in range(1, 8)] for k in ('L', 'R')}
        self.T_base = {'L': T_0_L, 'R': T_0_R}
        self.ref = None
        self.t0 = None
        self.last_phase = None
        self.last_ctrl = None
        self.metrics = dict(ep=0.0, dd=0.0, dq=0.0, tau=0.0)
        self.summary_done = False

        self.log_file = open(LOG_PATH, 'w', newline='')
        self.log = csv.writer(self.log_file)
        self.log.writerow(
            ['t', 'phase']
            + [f'q_{a}{i}' for a in 'LR' for i in range(1, 8)]
            + [f'qdes_{a}{i}' for a in 'LR' for i in range(1, 8)]
            + [f'tau_{a}{i}' for a in 'LR' for i in range(1, 8)]
            + [f'p_{a}_{c}' for a in 'LR' for c in 'xyz']
            + [f'pdes_{a}_{c}' for a in 'LR' for c in 'xyz']
            + ['pS_x', 'pS_y', 'pS_z'])
        self.get_logger().info(f"Log su {LOG_PATH}")

    # -- CTC --------------------------------------------------------------
    def ctc(self, arm, q, qd, q_d, qd_d, qdd_d):
        y = qdd_d + KD*(qd_d - qd) + KP*(q_d - q)
        B, n = self.dyn[arm].nonlinear(q, qd)
        return np.clip(B @ y + n, -TAU_MAX, TAU_MAX)


    # -- attivazione dei controller --------------------------------------
    def hold_and_activate(self, q, qd, now):
        """I controller di coppia partono --inactive: i giunti sono tenuti fermi nella posa iniziale da
        gz_ros2_control (hold_joints). Qui il nodo, a riferimento pronto, li attiva: nel frattempo pubblica
        la coppia di mantenimento (gravita' + PD) della posa a t = 0, cosi' al passaggio non c'e' alcun cedimento.
        Il tempo del riferimento parte solo ad attivazione avvenuta."""
        if self.sw_future is None:
            if not self.switch_cli.service_is_ready():
                if not self.warned_switch:
                    self.get_logger().warn("In attesa di /controller_manager/switch_controller ...")
                    self.warned_switch = True
                return
            req = SwitchController.Request()
            req.activate_controllers = list(CONTROLLERS)
            req.strictness = SwitchController.Request.BEST_EFFORT
            req.timeout = Duration(sec=5)
            self.sw_future, self.sw_t = self.switch_cli.call_async(req), now
            self.get_logger().info("Attivazione dei controller di coppia ...")
        self.publish_hold(q, qd)
        if (self.sw_future.done() or now - self.sw_t > 10.0) and self.shaker_ok:
            res = self.sw_future.result() if self.sw_future.done() else None
            if res is None or not res.ok:
                self.get_logger().warn("Attivazione non confermata (controller gia' attivi?): si procede comunque.")
            self.active, self.t0 = True, now

    def publish_hold(self, q, qd):
        des = self.ref(0.0)
        for k in ('L', 'R'):
            m = Float64MultiArray()
            m.data = self.ctc(k, q[k], qd[k], *des[k]).tolist()
            self.pub[k].publish(m)

    # -- reset dello shaker sul bancone (a inizio di ogni task) -----------
    def reset_shaker(self, now):
        """Riporta lo shaker sul bancone (posa P_S, orientamento identita') PRIMA di far partire il task.
        Il servizio set_pose viene richiamato finche' non risponde success (o per al piu' SHAKER_RESET_TIMEOUT s):
        cosi' uno shaker rimasto sospeso dall'esecuzione precedente viene sempre rimesso a terra."""
        if self.shaker_ok:
            return
        if self.reset_t0 is None:
            self.reset_t0 = now
        if now - self.reset_t0 > SHAKER_RESET_TIMEOUT:
            self.get_logger().warn("Reset dello shaker non confermato (timeout): si procede comunque.")
            self.shaker_ok = True
            return
        if self.reset_future is not None:
            if not self.reset_future.done():
                if now - self.reset_sent > 1.0:          # richiesta persa: ritenta
                    self.reset_future = None
                return
            res = self.reset_future.result()
            self.reset_future = None
            if res is not None and res.success:
                self.get_logger().info("Shaker riportato sul bancone.")
                self.shaker_ok = True
                return
        if not self.cli.service_is_ready():
            if not self.warned_srv:
                self.get_logger().warn(f"In attesa di /world/{WORLD}/set_pose per riportare lo shaker sul bancone ...")
                self.warned_srv = True
            return
        req = SetEntityPose.Request()
        req.entity.name = 'shaker'
        req.entity.type = Entity.MODEL
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = float(P_S[0]), float(P_S[1]), float(P_S[2] + Z_B)
        pose.orientation.w = 1.0
        req.pose = pose
        self.reset_future, self.reset_sent = self.cli.call_async(req), now

    # -- shaker ----------------------------------------------------------
    def update_shaker(self, now, t, q, p_S_ref):
        if self.last_shaker is not None and now - self.last_shaker < SHAKER_PERIOD:
            return
        if not self.cli.service_is_ready():
            if not self.warned_srv:
                self.get_logger().warn(f"Servizio /world/{WORLD}/set_pose non disponibile: lo shaker non verra' spostato "
                                       f"(controlla il bridge nel launch).")
                self.warned_srv = True
            return
        if self.pending is not None and not self.pending.done():
            return
        self.last_shaker = now

        if t < self.ref.t_d or t >= self.ref.t_g:                  # shaker appoggiato sul bancone (prima della presa / dopo il rilascio)
            pos, R = P_S.copy(), np.eye(3)
        else:                                                      # ancorato alle mani (pose misurate)
            T_S = {}
            for k in ('L', 'R'):
                T_e = compute_kinematics(q[k], self.T_base[k])[-1]
                T_S[k] = T_e @ np.linalg.inv(self.ref.T_h[k])
            pos = 0.5*(T_S['L'][:3, 3] + T_S['R'][:3, 3])
            R = T_S['R'][:3, :3]
        req = SetEntityPose.Request()
        req.entity.name = 'shaker'
        req.entity.type = Entity.MODEL
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = float(pos[0]), float(pos[1]), float(pos[2] + Z_B)
        qx, qy, qz, qw = rot_to_quat(R)
        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = map(float, (qx, qy, qz, qw))
        req.pose = pose
        self.pending = self.cli.call_async(req)

    # -- callback principale --------------------------------------------
    def state_callback(self, msg):
        pos = dict(zip(msg.name, msg.position))
        vel = dict(zip(msg.name, msg.velocity)) if msg.velocity else {}
        if not all(n in pos for k in ('L', 'R') for n in self.names[k]):
            return
        q = {k: np.array([pos[n] for n in self.names[k]]) for k in ('L', 'R')}
        qd = {k: np.array([vel.get(n, 0.0) for n in self.names[k]]) for k in ('L', 'R')}

        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec*1e-9
        now = stamp if stamp > 0 else self.get_clock().now().nanoseconds*1e-9
        if self.last_ctrl is not None and 0 <= now - self.last_ctrl < DT_CTRL - 1e-6:
            return
        self.last_ctrl = now

        if self.ref is None:
            self.ref = Reference(q, logger=self.get_logger().info)
            self.get_logger().info(
                f"Riferimento pronto: rientro {self.ref.T0:.1f} s, presa {T_REACH:.1f} s, "
                f"sollevamento {T_LIFT:.1f} s, shaking {T_SHAKE:.1f} s, abbassamento e rientro {T_LOWER + T_RELEASE + T_HOME:.1f} s (durata totale {self.ref.t_stop:.1f} s); "
                f"d0 = {self.ref.d0:.4f} m")

        self.reset_shaker(now)                      # shaker sul bancone prima che il task parta
        if not self.active:
            self.hold_and_activate(q, qd, now)
            if not self.active:
                return
        t = min(now - self.t0, self.ref.t_stop)
        ph = self.ref.phase_id(t)
        if ph != self.last_phase:
            self.get_logger().info(f"t = {t:5.2f} s  fase: {PHASES[ph]}")
            self.last_phase = ph

        des = self.ref(t)
        tau = {k: self.ctc(k, q[k], qd[k], *des[k]) for k in ('L', 'R')}
        for k in ('L', 'R'):
            m = Float64MultiArray()
            m.data = tau[k].tolist()
            self.pub[k].publish(m)

        # --- misure cartesiane e metriche ---
        p_e = {k: compute_kinematics(q[k], self.T_base[k])[-1][:3, 3] for k in ('L', 'R')}
        p_S_ref = self.ref.shaker_ref(t)
        p_des = {k: p_S_ref + self.ref.T_h[k][:3, 3] for k in ('L', 'R')}
        if self.ref.t_d <= t <= self.ref.t_f:
            m_ = self.metrics
            m_['ep'] = max(m_['ep'], max(np.linalg.norm(p_e[k] - p_des[k]) for k in ('L', 'R')))
            m_['dd'] = max(m_['dd'], abs(np.linalg.norm(p_e['L'] - p_e['R']) - self.ref.d0))
            m_['dq'] = max(m_['dq'], max(np.max(np.abs(q[k] - des[k][0])) for k in ('L', 'R')))
            m_['tau'] = max(m_['tau'], max(np.max(np.abs(tau[k])) for k in ('L', 'R')))
        if t >= self.ref.t_f and not self.summary_done:
            m_ = self.metrics
            self.get_logger().info(
                f"RISULTATI sollevamento+shaking: max |e_p| mano = {m_['ep']:.2e} m; "
                f"max |d - d0| tra le mani = {m_['dd']:.2e} m ({m_['dd']/self.ref.d0*100:.2f}% di d0 = {self.ref.d0:.4f} m); "
                f"max |q - q_d| = {np.degrees(m_['dq']):.3f} deg; max |tau| = {m_['tau']:.2f} N m")
            self.summary_done = True

        self.update_shaker(now, t, q, p_S_ref)

        self.log.writerow([f"{t:.4f}", ph]
                          + [f"{x:.6f}" for k in 'LR' for x in q[k]]
                          + [f"{x:.6f}" for k in 'LR' for x in des[k][0]]
                          + [f"{x:.5f}" for k in 'LR' for x in tau[k]]
                          + [f"{x:.6f}" for k in 'LR' for x in p_e[k]]
                          + [f"{x:.6f}" for k in 'LR' for x in p_des[k]]
                          + [f"{x:.6f}" for x in p_S_ref])

    def destroy_node(self):
        try:
            self.log_file.close()
        except Exception:
            pass
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = CTCTask2Node()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

