#!/usr/bin/env python3
"""
Task 3 in Gazebo: versamento del cocktail con il braccio destro, controllo a dinamica inversa (CTC).

Il task parte dallo shaker appoggiato sul bancone (come il Task 2): la presa e il sollevamento sono quelli del
Task 2 con il solo braccio destro; il braccio sinistro resta a riposo.

Sequenza:
  0) (solo se serve) rientro dalla posa misurata alla posa di riposo q^(0)            [quintico, 3 s]
  1) attesa a riposo                                                                  [1 s]
  2) PRESA in p_S - r_s e_y con pre-presa sopraelevata (CLIK+DLS+nullo, quintici)    [3 s]
  3) chiusura della presa (attesa + aggancio rigido shaker-pinza)                    [0.5 s]
  4) SOLLEVAMENTO dello shaker, quintico verticale 0 -> 0.55 m                        [1 s]
  5) AVVICINAMENTO della bocca al punto di versamento sopra il bicchiere (segmento)   [2 s]
  6) INCLINAZIONE attorno alla bocca, theta: 0 -> 100 gradi (quintico)                [3 s]
  7) VERSAMENTO a bocca ferma                                                         [1.5 s]
  8) RADDRIZZAMENTO, theta: 100 -> 0 gradi (quintico)                                 [3 s]
  9) RIPOSIZIONAMENTO dello shaker sul bancone in P_S (segmento, quintico)            [2 s]
 10) rilascio (attesa); da qui lo shaker resta appoggiato sul bancone                 [0.5 s]
 11) RIENTRO del braccio destro alla posa di riposo q^(0), quintico di giunto         [3 s]
 12) attesa finale

Riferimenti di giunto per 4-9: CLIK con feedforward lineare e angolare (matrice L, eq. clik_task3),
integrato offline a dt = 5 ms; q_d, qd_d, qdd_d sono poi inseguiti dal CTC.

Il carico utile al TCP del braccio destro e' quello dell'xacro (argomento payload_r). In Gazebo la massa di
un link non puo' variare a runtime: con PAYLOAD_UPDATE = False (default) il modello del controllore usa la stessa
massa costante del robot simulato; con PAYLOAD_UPDATE = True il modello segue lo svuotamento m_p(t)
(eq. massa_variabile) e il robot simulato resta a massa costante (prova di errore di modello).

Lo shaker e' un oggetto cinematico (solo visivo), ancorato rigidamente alla mano destra misurata dalla
chiusura presa fino al rilascio tramite /world/empty/set_pose. Il bicchiere e' un modello statico
(glass.urdf.xacro).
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
Y_OFFSET, Z_OFFSET = 0.55, 0.07
Z_B = 0.90               # quota della terna b nel mondo Gazebo (xacro: base_height)

MASS = np.array([1.2, 0.6, 1.8, 0.6, 1.2, 0.4, 0.5])
RAD = np.array([0.04, 0.04, 0.04, 0.04, 0.04, 0.04, 0.03])
IS_SPHERE = np.array([False, True, False, True, False, True, False])
F_V = 0.05
G0 = np.array([0.0, 0.0, -9.81])
TAU_MAX = 50.0

M_SHAKER = 0.6                    # shaker pieno [kg] (xacro: payload_r)
M_LIQ = 0.3                     # liquido contenuto [kg]
M_SH_EMPTY = M_SHAKER - M_LIQ     # shaker vuoto [kg]
PAYLOAD_UPDATE = False            # vedi docstring
M_PAYLOAD_L = 0.0                 # braccio sinistro: nessun carico (xacro: payload_l)

Q_POST_R = np.array([np.pi/3.2, -np.pi/18, 0.0, -np.pi/3.6, 0.0, -np.pi/8, 0.0])
TABLE_MARGIN = 0.025
Q_REST_R = np.array([np.pi/2, -np.pi/10, 0, -np.pi/1.7, 0, -np.pi/4, 0])
Q_REST_L = np.array([-np.pi/2, -np.pi/10, 0, -np.pi/1.7, 0, -np.pi/4, 0])
T_0_R = np.eye(4); T_0_R[:3, 3] = [0, -Y_OFFSET, Z_OFFSET]
T_0_L = np.eye(4); T_0_L[:3, 3] = [0, +Y_OFFSET, Z_OFFSET]
# ----------------------------------------------------------------------------
# Task 3
# ----------------------------------------------------------------------------
R_S = 0.04                                   # raggio dello shaker
P_S = np.array([0.30, 0.0, 0.0])             # shaker appoggiato sul bancone (centro di presa)
PREGRASP_DZ = 0.10                           # avvicinamento sopraelevato prima della discesa sul punto di presa [m]
Z_LIFT = 0.55
P_LIFT = P_S + np.array([0.0, 0.0, Z_LIFT])  # shaker a fine sollevamento
D_M = 0.10                                   # distanza bocca - origine di {S} lungo z_S
D_M_S = np.array([0.0, 0.0, D_M])
P_G = np.array([0.40, -0.20, -0.05])         # base del bicchiere: appoggiato sul bancone (z = Z_TABLE)
H_G, R_G = 0.10, 0.04
# Quota della bocca durante il versamento (terna b): 0.25 m offre maggiore margine dal bancone durante
# inclinazione e raddrizzamento riducendo il rischio che gomito/avambraccio scendano troppo.
Z_POUR = 0.280
P_POUR = np.array([P_G[0], P_G[1], Z_POUR])

Q_POST_R = np.array([np.pi/3.2, -np.pi/18, 0.0, -np.pi/3.6, 0.0, -np.pi/8, 0.0])

P_M0 = P_LIFT + D_M_S                        # bocca a inizio versamento (R_S = I)
R_AXIS = np.array([1.0, 0.0, 0.0])           # asse di inclinazione
THETA_MAX = np.radians(100.0)
T_A, T_T, T_HOLD_POUR, T_R = 2.0, 3.0, 1.5, 3.0   # avvicinamento, inclinazione, versamento, raddrizzamento
T_POUR_END = T_A + T_T + T_HOLD_POUR + T_R        # 9.5 s
T_BACK = 2.0                                 # riposizionamento dello shaker sul bancone
T_LIFT = 1.0                                 # sollevamento 0 -> Z_LIFT

# Guadagni del CLIK e parametri di inversione
K_GAIN = np.diag([25, 25, 25, 8, 8, 8])
K_P, K_O = K_GAIN[:3, :3], K_GAIN[3:, 3:]
K_DLS, K_N = 0.03, 0.65
DT_CLIK, N_MAX = 0.05, 1000
TOL_P = TOL_O = 5e-3
DT_TRACK = 0.005
KN_RAMP = 0.5            # attivazione/disattivazione graduale dello spazio nullo [s]

# Bancone: il braccio non deve mai intersecare il piano (z = Z_TABLE nella terna b; xacro: table_top_z).
Z_TABLE = -0.05
TABLE_MARGIN = 0.025     # margine minimo desiderato sopra il piano del bancone [m]
CLEAR_WARN = 0.015       # sotto questa distanza si segnala un avviso [m]


# Orientamento di presa: asse s orizzontale lungo x
S_DES_R = np.array([1.0, 0.0, 0.0])
A_DES_R = np.array([0.0, 1.0, 0.0])
CONTROLLERS = ['right_arm_effort_controller', 'left_arm_effort_controller']

# CTC: wn = 20 rad/s, zeta = 1
KP, KD = 400.0, 40.0

T_INIT, T_HOLD, T_REACH, T_GRASP, T_RELEASE, T_HOME, T_END = 3.0, 1.0, 3.0, 0.5, 0.5, 3.0, 1.5
DT_CTRL = 0.005
SHAKER_PERIOD = 0.01
WORLD = 'empty'
SHAKER_RESET_TIMEOUT = 10.0
LOG_PATH = os.path.expanduser('~/task3_gazebo_log.csv')

PHASES = ["rientro a riposo", "attesa", "presa", "chiusura presa", "sollevamento", "avvicinamento",
          "inclinazione", "versamento", "raddrizzamento", "riposizionamento", "rilascio", "rientro finale", "fine"]


# ----------------------------------------------------------------------------
# Cinematica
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


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def L_matrix(R_e, R_d):
    """Matrice L dell'errore di orientamento: e_o_dot = L^T w_d - L w_e (eq. Lmatrix)."""
    L = np.zeros((3, 3))
    for i in range(3):
        L -= 0.5*skew(R_d[:, i]) @ skew(R_e[:, i])
    return L


def Rx(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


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
                # per a == 0 il punto appartiene al frame i (n_giunti = i), altrimenti al frame i+1 (i+1)
                n_j = i if a == 0.0 else (i + 1)
                best = (cl, pt, n_j)
    return best


def table_clearance(q, T_base):
    """Minima distanza (superficie dei link - piano del bancone), includendo punti intermedi dei link."""
    fr = compute_kinematics(q, T_base)
    return _segment_clearance_samples(fr)[0]


def lowest_link_jacobian_z(q, T_base):
    """Restituisce (clearance, J_z_low) per il punto del segmento piu' vicino al piano."""
    fr = compute_kinematics(q, T_base)
    best_cl, best_p, best_n = _segment_clearance_samples(fr)
    J_z = np.zeros(7)
    for j in range(best_n):
        z_j = fr[j][:3, 2]
        p_j = fr[j][:3, 3]
        J_z[j] = np.cross(z_j, best_p - p_j)[2]
    return best_cl, J_z


def clik_step(q, q0_ref, T_base, p_des, R_des, v_ff, dt, kn):
    """Passo CLIK con DLS, nullo e feedforward lineare (omega_d = 0)."""
    frames = compute_kinematics(q, T_base)
    T_e = frames[-1]
    e_p = p_des - T_e[:3, 3]
    e_o = orientation_error(T_e[:3, :3], R_des)
    J = compute_jacobian(frames)
    J_dls = J.T @ np.linalg.inv(J @ J.T + K_DLS**2*np.eye(6))
    q_dot = J_dls @ (v_ff + K_GAIN @ np.concatenate((e_p, e_o))) \
        + (np.eye(7) - J_dls @ J) @ (kn*(q0_ref - q))
    return q + q_dot*dt, q_dot, np.linalg.norm(e_p), np.linalg.norm(e_o)


def clik_step_rot(q, q0_ref, T_base, p_des, R_des, v_d, w_d, dt, kn):
    """Passo CLIK del Task 3 (eq. clik_task3): feedforward lineare e angolare con la matrice L."""
    frames = compute_kinematics(q, T_base)
    T_e = frames[-1]
    p_e, R_e = T_e[:3, 3], T_e[:3, :3]
    e_p = p_des - p_e
    e_o = orientation_error(R_e, R_des)
    L = L_matrix(R_e, R_des)
    v_ref = np.concatenate((v_d + K_P @ e_p, np.linalg.solve(L, L.T @ w_d + K_O @ e_o)))
    J = compute_jacobian(frames)
    J_dls = J.T @ np.linalg.inv(J @ J.T + K_DLS**2*np.eye(6))
    q_dot = J_dls @ v_ref + (np.eye(7) - J_dls @ J) @ (kn*(q0_ref - q))
    return q + q_dot*dt, q_dot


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
# Riferimento del versamento (bocca ferma, rotazione attorno alla bocca)
# ----------------------------------------------------------------------------
def pour_reference(t):
    """Fase (1..4), p_M, theta, theta_dot, pM_dot; t dall'inizio dell'avvicinamento."""
    if t < T_A:
        s, ds, _ = quintic(t/T_A)
        return 1, P_M0 + s*(P_POUR - P_M0), 0.0, 0.0, ds/T_A*(P_POUR - P_M0)
    t2 = t - T_A
    z3 = np.zeros(3)
    if t2 < T_T:
        s, ds, _ = quintic(t2/T_T)
        return 2, P_POUR, THETA_MAX*s, THETA_MAX*ds/T_T, z3
    if t2 < T_T + T_HOLD_POUR:
        return 3, P_POUR, THETA_MAX, 0.0, z3
    s, ds, _ = quintic((t2 - T_T - T_HOLD_POUR)/T_R)
    return 4, P_POUR, THETA_MAX*(1 - s), -THETA_MAX*ds/T_R, z3


def payload_mass(t_pour):
    """Massa trasportata (eq. massa_variabile); t_pour dall'inizio dell'avvicinamento."""
    t3 = T_A + T_T
    s, _, _ = quintic((t_pour - t3)/T_HOLD_POUR)
    return M_SH_EMPTY + M_LIQ*(1.0 - s)


class Reference:
    """q_d, qd_d, qdd_d del braccio destro in funzione del tempo."""

    def __init__(self, q_meas, logger=None):
        self.q_init = q_meas['R'].copy()
        far = max(np.linalg.norm(q_meas['R'] - Q_REST_R), np.linalg.norm(q_meas['L'] - Q_REST_L)) > 0.05
        self.T0 = T_INIT if far else 0.0
        self.q_init_L = q_meas['L'].copy()

        # --- presa sul bancone + pre-presa sopraelevata per evitare urti col piano ---
        p_grasp = P_S + np.array([0, -R_S, 0])
        p_pregrasp = p_grasp + np.array([0, 0, PREGRASP_DZ])
        R_des = np.column_stack((np.cross(S_DES_R, A_DES_R), S_DES_R, A_DES_R))

        q_pre, it_pre, ep_pre, eo_pre = self._solve(Q_REST_R, p_pregrasp, R_des)
        q_c, it, ep, eo = self._solve(q_pre, p_grasp, R_des)

        T_S0 = np.eye(4); T_S0[:3, 3] = P_S
        T_e = compute_kinematics(q_c, T_0_R)[-1]
        self.T_h = np.linalg.inv(T_S0) @ T_e
        self.R_h, self.p_h = self.T_h[:3, :3], self.T_h[:3, 3]
        if logger:
            logger(f"pre-presa: {it_pre} iterazioni, |e_p|={ep_pre:.2e} m, |e_o|={eo_pre:.2e}")
            logger(f"presa di riferimento: {it} iterazioni, |e_p|={ep:.2e} m, |e_o|={eo:.2e}; "
                   f"p_hR^S = {np.round(self.p_h, 4).tolist()}")

        self.q_pregrasp = (q_pre + np.pi) % (2*np.pi) - np.pi
        self.q_grasp = (q_c + np.pi) % (2*np.pi) - np.pi
        if logger:
            logger(f"presa: q = {np.round(np.degrees(self.q_grasp), 2).tolist()} deg")

        self._build_tracking()

        # --- linea del tempo ---
        self.t_a = self.T0
        self.t_b = self.t_a + T_HOLD
        self.t_c = self.t_b + T_REACH               # mano sulla presa
        self.t_d = self.t_c + T_GRASP               # inizio sollevamento
        self.t_e = self.t_d + T_LIFT                # inizio avvicinamento
        self.t_f = self.t_e + T_A                   # inizio inclinazione
        self.t_g = self.t_f + T_T                   # inizio versamento
        self.t_h = self.t_g + T_HOLD_POUR           # inizio raddrizzamento
        self.t_i = self.t_h + T_R                   # inizio riposizionamento
        self.t_j = self.t_i + T_BACK                # rilascio
        self.t_k = self.t_j + T_RELEASE             # inizio rientro
        self.t_l = self.t_k + T_HOME
        self.t_stop = self.t_l + T_END

        # --- verifica: distanza minima dal bancone lungo tutto il riferimento (campionato a 10 ms) ---
        ts = np.arange(self.t_a, self.t_stop, 0.01)
        cl = [table_clearance(self.right(t)[0], T_0_R) for t in ts]
        i = int(np.argmin(cl))
        self.min_clearance = cl[i]
        if logger:
            msg = (f"distanza minima braccio destro - bancone: {cl[i]*100:.2f} cm "
                   f"a t = {ts[i]:.2f} s (fase: {PHASES[self.phase_id(ts[i])]})")
            logger(msg if cl[i] >= CLEAR_WARN else "ATTENZIONE: " + msg + " -> rischio di intersezione")

    def _solve(self, q0, p_des, R_des):
        q = q0.copy()
        for it in range(N_MAX):
            q, _, ep, eo = clik_step(q, q0, T_0_R, p_des, R_des, np.zeros(6), DT_CLIK, K_N)
            if ep < TOL_P and eo < TOL_O:
                return q, it + 1, ep, eo
        return q, N_MAX, ep, eo

    # -- riferimenti nello spazio operativo -----------------------------
    def hand_reference(self, t):
        """t dall'inizio del sollevamento. Restituisce p_e_d, R_e_d, v_e_d, w_e_d, p_S, R_S."""
        z3 = np.zeros(3)
        if t < T_LIFT:                                        # sollevamento verticale
            s, ds, _ = quintic(t/T_LIFT)
            p_S, v_S = P_S + np.array([0, 0, Z_LIFT*s]), np.array([0, 0, Z_LIFT*ds/T_LIFT])
            R_Sx, w_S = np.eye(3), z3
        elif t <= T_LIFT + T_POUR_END:                        # avvicinamento, inclinazione, versamento, raddrizzamento
            _, p_M, th, thd, pM_dot = pour_reference(t - T_LIFT)
            R_Sx = Rx(th)
            w_S = thd*R_AXIS
            p_S = p_M - R_Sx @ D_M_S                          # vincolo di pivot (eq. pivot)
            v_S = pM_dot - np.cross(w_S, R_Sx @ D_M_S)
        else:                                                 # riposizionamento sul bancone
            s, ds, _ = quintic((t - T_LIFT - T_POUR_END)/T_BACK)
            p_end = P_POUR - D_M_S                            # R_S = I a fine raddrizzamento
            p_S = p_end + s*(P_S - p_end)
            v_S = ds/T_BACK*(P_S - p_end)
            R_Sx, w_S = np.eye(3), z3
        p_e = p_S + R_Sx @ self.p_h
        R_e = R_Sx @ self.R_h
        v_e = v_S + np.cross(w_S, R_Sx @ self.p_h)            # trasporto rigido (eq. trasporto_rigido)
        return p_e, R_e, v_e, w_S, p_S, R_Sx

    def _build_tracking(self):
        T_tot = T_LIFT + T_POUR_END + T_BACK
        n = int(round(T_tot/DT_TRACK))
        q = self.q_grasp.copy()
        Q, QD = [], []
        for i in range(n + 1):
            t = i*DT_TRACK
            p_e, R_e, v_e, w_e, _, _ = self.hand_reference(t)

            in_pour_tilt = (T_LIFT + T_A) <= t <= (T_LIFT + T_A + T_T + T_HOLD_POUR + T_R)
            ramp = quintic(t/KN_RAMP)[0] * quintic((T_tot - t)/KN_RAMP)[0]
            kn_base = (0.15 * K_N * ramp) if in_pour_tilt else (0.45 * K_N * ramp)

            q_new, q_dot = clik_step_rot(q, Q_POST_R, T_0_R, p_e, R_e, v_e, w_e, DT_TRACK, kn_base)

            if table_clearance(q_new, T_0_R) < TABLE_MARGIN:
                for alpha in (0.6, 0.25, 0.0):
                    q_try, qd_try = clik_step_rot(
                        q, Q_POST_R, T_0_R, p_e, R_e, v_e, w_e, DT_TRACK, alpha * kn_base)
                    q_new, q_dot = q_try, qd_try
                    if table_clearance(q_new, T_0_R) >= TABLE_MARGIN:
                        break

            for _ in range(6):
                cl_now, J_z = lowest_link_jacobian_z(q_new, T_0_R)
                if cl_now >= TABLE_MARGIN:
                    break
                dz_needed = (TABLE_MARGIN - cl_now) * 0.6
                denom = float(np.dot(J_z, J_z)) + 1e-4
                q_new = q_new + (J_z / denom) * dz_needed
                q_dot = (q_new - q) / DT_TRACK

            Q.append(q.copy())
            QD.append(q_dot)
            q = q_new
        self.Q, self.QD = np.array(Q), np.array(QD)
        QDD = np.gradient(self.QD, DT_TRACK, axis=0)
        w = 5
        ker = np.ones(w)/w
        self.QDD = np.column_stack([np.convolve(np.pad(QDD[:, j], w//2, mode='edge'), ker, mode='valid')
                                    for j in range(7)])
        self.q_end = self.Q[-1].copy()




    def phase_id(self, t):
        for i, tt in enumerate((self.t_a, self.t_b, self.t_c, self.t_d, self.t_e, self.t_f, self.t_g,
                                self.t_h, self.t_i, self.t_j, self.t_k, self.t_l)):
            if t < tt:
                return i
        return 12

    def shaker_attached(self, t):
        return self.t_c <= t < self.t_j

    def right(self, t):
        z = np.zeros(7)
        ph = self.phase_id(t)
        if ph == 0:
            s, ds, dds = quintic(t/self.T0)
            dq = Q_REST_R - self.q_init
            return self.q_init + s*dq, ds/self.T0*dq, dds/self.T0**2*dq
        if ph == 1:
            return Q_REST_R.copy(), z, z
        if ph == 2:
            # 0.0 -> 0.7: da Q_REST_R a q_pregrasp (sopraelevata)
            # 0.7 -> 1.0: discesa verticale controllata da q_pregrasp a q_grasp
            u = float(np.clip((t - self.t_b)/T_REACH, 0.0, 1.0))
            if u < 0.7:
                s, ds, dds = quintic(u/0.7)
                dq = self.q_pregrasp - Q_REST_R
                scale = 1.0 / (0.7 * T_REACH)
                return Q_REST_R + s*dq, ds*scale*dq, dds*(scale**2)*dq
            s, ds, dds = quintic((u - 0.7)/0.3)
            dq = self.q_grasp - self.q_pregrasp
            scale = 1.0 / (0.3 * T_REACH)
            return self.q_pregrasp + s*dq, ds*scale*dq, dds*(scale**2)*dq
        if ph == 3:
            return self.q_grasp.copy(), z, z
        if 4 <= ph <= 9:
            x = (t - self.t_d)/DT_TRACK
            i = min(int(x), len(self.Q) - 2)
            f = min(x - i, 1.0)
            lerp = lambda A: A[i] + f*(A[i + 1] - A[i])
            return lerp(self.Q), lerp(self.QD), lerp(self.QDD)
        if ph == 10:
            return self.q_end.copy(), z, z
        if ph == 11:
            s, ds, dds = quintic((t - self.t_k)/T_HOME)
            dq = Q_REST_R - self.q_end
            return self.q_end + s*dq, ds/T_HOME*dq, dds/T_HOME**2*dq
        return Q_REST_R.copy(), z, z

    def __call__(self, t):
        z = np.zeros(7)
        if self.phase_id(t) == 0:
            s, ds, dds = quintic(t/self.T0)
            dq = Q_REST_L - self.q_init_L
            left = (self.q_init_L + s*dq, ds/self.T0*dq, dds/self.T0**2*dq)
        else:
            left = (Q_REST_L.copy(), z, z)
        return {'L': left, 'R': self.right(t)}


# ----------------------------------------------------------------------------
# Dinamica del singolo braccio (Lagrange)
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
        if self.m_pl > 0:
            Jp = np.cross(Z[:, :7], P[:, 7][:, None, :] - P[:, :7]).transpose(0, 2, 1)
            B += self.m_pl*Jp.transpose(0, 2, 1) @ Jp
            g += -self.m_pl*np.einsum('k,mkj->mj', G0, Jp)
        return B, g

    def nonlinear(self, q, qd):
        """B(q) e n = C(q,qd) qd + Fv qd + g(q), con C dai simboli di Christoffel."""
        eps = 1e-6
        B_all, g_all = self._batch(np.vstack([q, q + eps*np.eye(7)]))
        B, g = B_all[0], g_all[0]
        dB = (B_all[1:] - B)/eps
        c = 0.5*(np.einsum('kij->ijk', dB) + np.einsum('jik->ijk', dB) - dB)
        Cqd = np.einsum('ijk,j,k->i', c, qd, qd)
        return B, Cqd + F_V*qd + g


# ----------------------------------------------------------------------------
# Nodo ROS 2
# ----------------------------------------------------------------------------
class CTCTask3Node(Node):
    def __init__(self):
        super().__init__('ctc_task3_node')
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
        self.T_hand_to_shaker = None
        self.T_S_last = np.eye(4); self.T_S_last[:3, 3] = P_S

        self.dyn = {'R': ArmDynamics(T_0_R, M_SHAKER), 'L': ArmDynamics(T_0_L, M_PAYLOAD_L)}
        self.names = {k: [f"{k}_joint_{i}" for i in range(1, 8)] for k in ('L', 'R')}
        self.ref = None
        self.t0 = None
        self.last_phase = None
        self.last_ctrl = None
        self.metrics = dict(ep=0.0, dM=0.0, dq=0.0, tau=0.0)
        self.summary_done = False

        self.log_file = open(LOG_PATH, 'w', newline='')
        self.log = csv.writer(self.log_file)
        self.log.writerow(
            ['t', 'phase']
            + [f'q_{a}{i}' for a in 'LR' for i in range(1, 8)]
            + [f'qdes_{a}{i}' for a in 'LR' for i in range(1, 8)]
            + [f'tau_{a}{i}' for a in 'LR' for i in range(1, 8)]
            + [f'p_{a}_{c}' for a in 'LR' for c in 'xyz']
            + ['pdes_R_x', 'pdes_R_y', 'pdes_R_z']
            + ['pM_x', 'pM_y', 'pM_z', 'delta_M', 'theta_deg', 'm_p'])
        self.get_logger().info(f"Log su {LOG_PATH}")

    # -- CTC --------------------------------------------------------------
    def ctc(self, arm, q, qd, q_d, qd_d, qdd_d, m_pl=None):
        if m_pl is not None:
            self.dyn[arm].m_pl = m_pl
        y = qdd_d + KD*(qd_d - qd) + KP*(q_d - q)
        B, n = self.dyn[arm].nonlinear(q, qd)
        return np.clip(B @ y + n, -TAU_MAX, TAU_MAX)

    def model_mass(self, t):
        if PAYLOAD_UPDATE and self.ref.t_e <= t < self.ref.t_i:
            return payload_mass(t - self.ref.t_e)
        return M_SHAKER

    # -- attivazione dei controller --------------------------------------
    def hold_and_activate(self, q, qd, now):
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

    # -- shaker: reset all'inizio e aggancio rigido alla pinza ------------
    def _set_shaker(self, pos, R):
        req = SetEntityPose.Request()
        req.entity.name = 'shaker'
        req.entity.type = Entity.MODEL
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = float(pos[0]), float(pos[1]), float(pos[2] + Z_B)
        qx, qy, qz, qw = rot_to_quat(R)
        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = map(float, (qx, qy, qz, qw))
        req.pose = pose
        return self.cli.call_async(req)

    def reset_shaker(self, now):
        """Riporta lo shaker sul bancone (P_S) PRIMA di far partire il task."""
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
                if now - self.reset_sent > 1.0:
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
                self.get_logger().warn(f"In attesa di /world/{WORLD}/set_pose ...")
                self.warned_srv = True
            return
        self.reset_future, self.reset_sent = self._set_shaker(P_S, np.eye(3)), now

    def shaker_pose(self, t, q_r):
        """Posa effettiva di {S}: ancorata alla mano destra una volta stabilizzata la presa."""
        T_e = compute_kinematics(q_r, T_0_R)[-1]
        if self.ref.shaker_attached(t):
            # Attende un breve assestamento dopo l'inizio della chiusura presa (t_c)
            # per evitare di "fotografare" un offset inclinato durante l'arrivo
            if self.T_hand_to_shaker is None and t >= self.ref.t_c + min(0.35, 0.7 * T_GRASP):
                self.T_hand_to_shaker = np.linalg.inv(self.ref.T_h)
            if self.T_hand_to_shaker is not None:
                T_S = T_e @ self.T_hand_to_shaker
                self.T_S_last = T_S.copy()
                return T_S[:3, 3], T_S[:3, :3]
        if t >= self.ref.t_j:
            p_rel = self.T_S_last[:3, 3].copy()
            p_rel[2] = max(p_rel[2], Z_TABLE + R_S)
            self.T_S_last[:3, 3] = p_rel
            return self.T_S_last[:3, 3], self.T_S_last[:3, :3]
        self.T_S_last = np.eye(4); self.T_S_last[:3, 3] = P_S
        return P_S.copy(), np.eye(3)


    def update_shaker(self, now, t, q_r):
        if self.last_shaker is not None and now - self.last_shaker < SHAKER_PERIOD:
            return
        if not self.cli.service_is_ready():
            return
        if self.pending is not None and not self.pending.done():
            return
        self.last_shaker = now
        pos, R = self.shaker_pose(t, q_r)
        self.pending = self._set_shaker(pos, R)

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
                f"Riferimento pronto: rientro {self.ref.T0:.1f} s, presa {T_REACH:.1f} s, sollevamento {T_LIFT:.1f} s, versamento "
                f"{T_POUR_END:.1f} s, riposizionamento {T_BACK:.1f} s, rientro {T_HOME:.1f} s "
                f"(durata totale {self.ref.t_stop:.1f} s); aggiornamento carico: {PAYLOAD_UPDATE}")

        self.reset_shaker(now)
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
        m_model = self.model_mass(t)
        tau = {'R': self.ctc('R', q['R'], qd['R'], *des['R'], m_pl=m_model),
               'L': self.ctc('L', q['L'], qd['L'], *des['L'])}
        for k in ('L', 'R'):
            m = Float64MultiArray()
            m.data = tau[k].tolist()
            self.pub[k].publish(m)

        # --- misure: mano, bocca dello shaker (effettiva), scostamento laterale dal bicchiere ---
        T_e = compute_kinematics(q['R'], T_0_R)[-1]
        p_e = T_e[:3, 3]
        T_offset = self.T_hand_to_shaker if self.T_hand_to_shaker is not None else np.linalg.inv(self.ref.T_h)
        T_S_eff = T_e @ T_offset
        p_M = T_S_eff[:3, 3] + T_S_eff[:3, :3] @ D_M_S
        delta_M = np.linalg.norm(p_M[:2] - P_G[:2])
        theta = 0.0
        p_e_d = p_e.copy()
        if t >= self.ref.t_d:
            p_e_d = self.ref.hand_reference(min(t - self.ref.t_d, T_LIFT + T_POUR_END + T_BACK))[0]
        if self.ref.t_e <= t:
            theta = np.degrees(pour_reference(min(t - self.ref.t_e, T_POUR_END))[2])

        if self.ref.t_f <= t < self.ref.t_i:
            m_ = self.metrics
            m_['ep'] = max(m_['ep'], np.linalg.norm(p_e - p_e_d))
            m_['dM'] = max(m_['dM'], delta_M)
            m_['dq'] = max(m_['dq'], np.max(np.abs(q['R'] - des['R'][0])))
            m_['tau'] = max(m_['tau'], np.max(np.abs(tau['R'])))
        if t >= self.ref.t_i and not self.summary_done:
            m_ = self.metrics
            self.get_logger().info(
                f"RISULTATI versamento: max |e_p| mano = {m_['ep']:.2e} m; "
                f"max delta_M (bocca-bicchiere, piano xy) = {m_['dM']:.2e} m ({m_['dM']/R_G*100:.2f}% di r_g = {R_G} m); "
                f"max |q - q_d| = {np.degrees(m_['dq']):.3f} deg; max |tau| = {m_['tau']:.2f} N m")
            self.summary_done = True

        self.update_shaker(now, t, q['R'])

        self.log.writerow([f"{t:.4f}", ph]
                          + [f"{x:.6f}" for k in 'LR' for x in q[k]]
                          + [f"{x:.6f}" for k in 'LR' for x in des[k][0]]
                          + [f"{x:.5f}" for k in 'LR' for x in tau[k]]
                          + [f"{x:.6f}" for k in 'LR' for x in (compute_kinematics(q[k], T_0_L if k == 'L' else T_0_R)[-1][:3, 3])]
                          + [f"{x:.6f}" for x in p_e_d]
                          + [f"{x:.6f}" for x in p_M] + [f"{delta_M:.6f}", f"{theta:.3f}", f"{m_model:.4f}"])

    def destroy_node(self):
        try:
            self.log_file.close()
        except Exception:
            pass
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = CTCTask3Node()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

