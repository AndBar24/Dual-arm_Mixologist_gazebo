#!/usr/bin/env python3
"""
Task 1 (saluto) in Gazebo: riproduce task1.py con controllo a dinamica inversa (CTC).

Sequenza:
  0) (solo se serve) rientro dalla posa misurata alla posa di riposo q^(0)   [quintico, 3 s]
  1) attesa a riposo                                                         [1 s]
  2) RAGGIUNGIMENTO: posa finale = quella del CLIK+DLS+spazio nullo di task1.py, raggiunta con quintico di giunto
  3) SALUTO: q_{R,5}(t) = q5_fin + A sin(2 pi f t), A = 25 deg, f = 0.5 Hz, 3 cicli
  4) RIENTRO alla posa di riposo q^(0), quintico di giunto                  [3 s]
  5) attesa finale
Il braccio sinistro resta in q_L^(0) (stesso controllore CTC).

Il modello dinamico (B, C, g, Fv) usa ESATTAMENTE i parametri scritti nell'xacro.
"""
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
D = np.array([0.10, 0.0, 0.35, 0.0, 0.35, 0.0, 0.15])      # d_i della DH
ALPHA = np.array([-np.pi/2, np.pi/2, -np.pi/2, np.pi/2, -np.pi/2, np.pi/2, 0.0])
Y_OFFSET, Z_OFFSET = 0.55, 0.05          # interasse dei bracci 2*Y_OFFSET = 1.10 m (xacro: y_offset)

MASS = np.array([1.2, 0.6, 1.8, 0.6, 1.2, 0.4, 0.5])
RAD = np.array([0.04, 0.04, 0.04, 0.04, 0.04, 0.04, 0.03])
IS_SPHERE = np.array([False, True, False, True, False, True, False])
F_V = 0.05
G0 = np.array([0.0, 0.0, -9.81])
TAU_MAX = 50.0

# Pose
Q_REST_R = np.array([np.pi/2, -np.pi/10, 0, -np.pi/1.7, 0, -np.pi/4, 0])
Q_REST_L = np.array([-np.pi/2, -np.pi/10, 0, -np.pi/1.7, 0, -np.pi/4, 0])
T_0_R = np.eye(4); T_0_R[:3, 3] = [0, -Y_OFFSET, Z_OFFSET]
T_0_L = np.eye(4); T_0_L[:3, 3] = [0, +Y_OFFSET, Z_OFFSET]

# Task 1 (identici a task1.py)
P_DES = np.array([0.40, -0.20, 0.65])
R_DES = np.eye(3)
K_GAIN = np.diag([15, 15, 15, 5, 5, 5])
K_DLS, K_N = 0.03, 0.5
DT_CLIK, N_MAX = 0.01, 3000
TOL_P = TOL_O = 5e-3
F_WAVE, A_WAVE, N_CYCLES = 0.5, np.radians(25.0), 3

# Shaker: a inizio task viene riportato sul bancone (stessi valori di ctc_task2_gazebo.py)
Z_B = 0.90                       # quota della terna b nel mondo Gazebo (xacro: base_height)
P_S = np.array([0.30, 0.0, 0.0])  # posa dello shaker appoggiato (origine mesh = centro di presa)
WORLD = 'empty'
SHAKER_RESET_TIMEOUT = 10.0      # max attesa per il reset dello shaker [s]

CONTROLLERS = ['right_arm_effort_controller', 'left_arm_effort_controller']

# CTC (Cap. Controllo): wn = 20 rad/s, zeta = 1
KP, KD = 400.0, 40.0

T_INIT, T_HOLD, T_END = 3.0, 1.0, 2.0
T_HOME = 3.0           # rientro finale alla posa di riposo [s]
T_REACH = 3.0          # durata del raggiungimento con legge quintica [s]
DT_REF = 0.005          # passo della griglia di riferimento (= periodo di controllo)


# ----------------------------------------------------------------------------
# Cinematica (identica a task1.py)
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


# ----------------------------------------------------------------------------
# Generazione del riferimento (stesso algoritmo di task1.py, senza i plot)
# ----------------------------------------------------------------------------
def task1_final_pose():
    """Esattamente il CLIK + DLS + spazio nullo di task1.py (dt = 0.01 s, K, k, k_n identici):
    restituisce la configurazione finale q_R^(1) (159 iterazioni -> 57.78, 35.22, -35.27, 48.79, 19.87,
    -79.67, -31.55 gradi) che il saluto usa come centro dell'oscillazione."""
    q = Q_REST_R.copy()
    for _ in range(N_MAX):
        frames = compute_kinematics(q, T_0_R)
        T_e = frames[-1]
        p_e, R_e = T_e[:3, 3], T_e[:3, :3]
        e_p = P_DES - p_e
        e_o = 0.5*(np.cross(R_e[:, 0], R_DES[:, 0]) + np.cross(R_e[:, 1], R_DES[:, 1])
                   + np.cross(R_e[:, 2], R_DES[:, 2]))
        if np.linalg.norm(e_p) < TOL_P and np.linalg.norm(e_o) < TOL_O:
            break
        J = compute_jacobian(frames)
        J_dls = J.T @ np.linalg.inv(J @ J.T + K_DLS**2*np.eye(6))
        q_dot = J_dls @ K_GAIN @ np.concatenate((e_p, e_o)) \
            + (np.eye(7) - J_dls @ J) @ (K_N*(Q_REST_R - q))
        q = q + q_dot*DT_CLIK
    return q


def quintic(tau):
    s = 10*tau**3 - 15*tau**4 + 6*tau**5
    ds = 30*tau**2 - 60*tau**3 + 30*tau**4
    dds = 60*tau - 180*tau**2 + 120*tau**3
    return s, ds, dds


class Reference:
    """q_d, qd_d, qdd_d del braccio destro in funzione del tempo."""

    def __init__(self, q_meas):
        # fase 0: rientro a riposo solo se la posa misurata e' lontana
        self.q_init = q_meas.copy()
        self.T0 = T_INIT if np.linalg.norm(q_meas - Q_REST_R) > 0.05 else 0.0

        # fase 2: raggiungimento. La posa di arrivo e' quella calcolata da task1.py (CLIK+DLS+nullo);
        # il transitorio del CLIK "a gradino" di task1.py pero' chiede fino a ~37 rad/s e
        # ~1000 rad/s^2 (irrealizzabile con |tau| <= 50 N m), quindi si arriva alla stessa
        # configurazione con un quintico nello spazio dei giunti (velocita'/accelerazione nulle agli estremi).
        self.q_fin = task1_final_pose()
        self.T_reach = T_REACH
        self.n = int(round(T_REACH/DT_REF))
        dq = self.q_fin - Q_REST_R
        tau_g = np.linspace(0.0, 1.0, self.n + 1)
        sg, dsg, ddsg = quintic(tau_g)
        self.qg = Q_REST_R + np.outer(sg, dq)
        self.qdg = np.outer(dsg/T_REACH, dq)
        self.qddg = np.outer(ddsg/T_REACH**2, dq)

        self.t_hold = self.T0
        self.t_reach = self.t_hold + T_HOLD
        self.t_wave = self.t_reach + T_REACH
        self.t_end = self.t_wave + N_CYCLES/F_WAVE
        self.t_home = self.t_end + T_HOME
        self.t_stop = self.t_home + T_END

    def phase(self, t):
        if t < self.t_hold: return "rientro a riposo"
        if t < self.t_reach: return "attesa"
        if t < self.t_wave: return "raggiungimento"
        if t < self.t_end: return "saluto"
        if t < self.t_home: return "rientro finale"
        return "fine"

    def __call__(self, t):
        z = np.zeros(7)
        if t < self.t_hold:                                      # 0) rientro
            s, ds, dds = quintic(t/self.T0)
            dq = Q_REST_R - self.q_init
            return self.q_init + s*dq, ds/self.T0*dq, dds/self.T0**2*dq
        if t < self.t_reach:                                     # 1) attesa
            return Q_REST_R.copy(), z, z
        if t < self.t_wave:                                      # 2) raggiungimento
            x = (t - self.t_reach)/DT_REF
            k = min(int(x), len(self.qg) - 2)
            f = min(x - k, 1.0)
            lerp = lambda A: A[k] + f*(A[k+1] - A[k])
            return lerp(self.qg), lerp(self.qdg), lerp(self.qddg)
        if t < self.t_end:                                       # 3) saluto
            ts = t - self.t_wave
            w = 2*np.pi*F_WAVE
            q, qd, qdd = self.q_fin.copy(), z.copy(), z.copy()
            q[4] += A_WAVE*np.sin(w*ts)
            qd[4] = A_WAVE*w*np.cos(w*ts)
            qdd[4] = -A_WAVE*w**2*np.sin(w*ts)
            return q, qd, qdd
        if t < self.t_home:                                      # 4) rientro a riposo (q5 e' tornato in q5_fin)
            s, ds, dds = quintic((t - self.t_end)/T_HOME)
            dq = Q_REST_R - self.q_fin
            return self.q_fin + s*dq, ds/T_HOME*dq, dds/T_HOME**2*dq
        return Q_REST_R.copy(), z, z                             # 5) attesa finale a riposo


# ----------------------------------------------------------------------------
# Dinamica del singolo braccio (Lagrange, Cap. Dinamica)
# ----------------------------------------------------------------------------
class ArmDynamics:
    def __init__(self, T_base):
        self.T_base = T_base
        self.Izz = np.where(IS_SPHERE, 0.4*MASS*RAD**2, 0.5*MASS*RAD**2)
        self.Ixx = np.where(IS_SPHERE, 0.4*MASS*RAD**2,
                            MASS*(3*RAD**2 + D**2)/12.0)

    def inertia_gravity(self, q):
        frames = compute_kinematics(q, self.T_base)
        Z = np.array([f[:3, 2] for f in frames[:7]])      # z_{j-1}
        P = np.array([f[:3, 3] for f in frames[:7]])      # p_{j-1}
        B = np.zeros((7, 7))
        g = np.zeros(7)
        for i in range(7):                      # link i+1: segmento O_i -> O_{i+1} lungo z_i
            n = i + 1
            p_c = P[i] + Z[i]*D[i]/2.0
            Jp = np.zeros((3, 7)); Jo = np.zeros((3, 7))
            Jp[:, :n] = np.cross(Z[:n], p_c - P[:n]).T
            Jo[:, :n] = Z[:n].T
            zz = np.outer(Z[i], Z[i])
            I_w = self.Izz[i]*zz + self.Ixx[i]*(np.eye(3) - zz)
            B += MASS[i]*Jp.T @ Jp + Jo.T @ I_w @ Jo
            g += -MASS[i]*(G0 @ Jp)
        return B, g

    def nonlinear(self, q, qd, coriolis=True):
        """n = C(q,qd) qd + Fv qd + g(q), con C dai simboli di Christoffel (dB/dq per differenze finite in avanti)."""
        B, g = self.inertia_gravity(q)
        if not coriolis:
            return B, F_V*qd + g
        eps = 1e-6
        dB = np.zeros((7, 7, 7))                # dB[k] = dB/dq_k
        for k in range(7):
            dq = np.zeros(7); dq[k] = eps
            dB[k] = (self.inertia_gravity(q + dq)[0] - B)/eps
        # c_ijk = 1/2 (dB_ij/dq_k + dB_ik/dq_j - dB_jk/dq_i)
        c = 0.5*(np.einsum('kij->ijk', dB) + np.einsum('jik->ijk', dB) - dB)
        Cqd = np.einsum('ijk,j,k->i', c, qd, qd)
        return B, Cqd + F_V*qd + g


# ----------------------------------------------------------------------------
# Nodo ROS 2
# ----------------------------------------------------------------------------
class CTCTask1Node(Node):
    def __init__(self):
        super().__init__('ctc_task1_node')
        self.pub_right = self.create_publisher(Float64MultiArray, '/right_arm_effort_controller/commands', 10)
        self.pub_left = self.create_publisher(Float64MultiArray, '/left_arm_effort_controller/commands', 10)
        self.create_subscription(JointState, '/joint_states', self.state_callback, 10)
        self.cli = self.create_client(SetEntityPose, f'/world/{WORLD}/set_pose')
        self.warned_srv = False

        self.dyn_r, self.dyn_l = ArmDynamics(T_0_R), ArmDynamics(T_0_L)
        self.names_r = [f"R_joint_{i}" for i in range(1, 8)]
        self.names_l = [f"L_joint_{i}" for i in range(1, 8)]
        self.switch_cli = self.create_client(SwitchController, '/controller_manager/switch_controller')
        self.sw_future, self.sw_t, self.warned_switch, self.active = None, 0.0, False, False
        self.ref = None
        self.t0 = None
        self.last_phase = None
        self.last_ctrl = None
        self.shaker_ok, self.reset_future, self.reset_sent, self.reset_t0 = False, None, 0.0, None

    def ctc(self, dyn, q, qd, q_d, qd_d, qdd_d, coriolis=True):
        y = qdd_d + KD*(qd_d - qd) + KP*(q_d - q)
        B, n = dyn.nonlinear(q, qd, coriolis)
        return np.clip(B @ y + n, -TAU_MAX, TAU_MAX)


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
        qd_des, qdd_v, qdd_a = self.ref(0.0)
        z = np.zeros(7)
        tau_r = self.ctc(self.dyn_r, q['R'], qd['R'], qd_des, qdd_v, qdd_a)
        tau_l = self.ctc(self.dyn_l, q['L'], qd['L'], Q_REST_L, z, z, coriolis=False)
        mr, ml = Float64MultiArray(), Float64MultiArray()
        mr.data, ml.data = tau_r.tolist(), tau_l.tolist()
        self.pub_right.publish(mr)
        self.pub_left.publish(ml)

    def state_callback(self, msg):
        pos = dict(zip(msg.name, msg.position))
        vel = dict(zip(msg.name, msg.velocity)) if msg.velocity else {}
        if not all(n in pos for n in self.names_r + self.names_l):
            return
        q_r = np.array([pos[n] for n in self.names_r])
        q_l = np.array([pos[n] for n in self.names_l])
        qd_r = np.array([vel.get(n, 0.0) for n in self.names_r])
        qd_l = np.array([vel.get(n, 0.0) for n in self.names_l])

        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec*1e-9
        now = stamp if stamp > 0 else self.get_clock().now().nanoseconds*1e-9

        # /joint_states puo' arrivare a 1 kHz: il controllo gira a 200 Hz (DT_REF), il comando resta mantenuto
        if self.last_ctrl is not None and 0 <= now - self.last_ctrl < DT_REF - 1e-6:
            return
        self.last_ctrl = now

        if self.ref is None:                       # primo campione: genera il riferimento
            self.ref = Reference(q_r)
            self.get_logger().info(
                f"Riferimento pronto: rientro {self.ref.T0:.1f} s, raggiungimento "
                f"{self.ref.T_reach:.2f} s (quintico nello spazio dei giunti), saluto "
                f"{N_CYCLES/F_WAVE:.1f} s, rientro {T_HOME:.1f} s. q5_fin = {np.degrees(self.ref.q_fin[4]):.2f} deg")

        self.reset_shaker(now)                      # shaker sul bancone prima che il task parta
        if not self.active:
            self.hold_and_activate({'L': q_l, 'R': q_r}, {'L': qd_l, 'R': qd_r}, now)
            if not self.active:
                return
        t = min(now - self.t0, self.ref.t_stop)
        ph = self.ref.phase(t)
        if ph != self.last_phase:
            self.get_logger().info(f"t = {t:5.2f} s  fase: {ph}")
            self.last_phase = ph

        qd_des, qdd_des_v, qdd_des_a = self.ref(t)
        tau_r = self.ctc(self.dyn_r, q_r, qd_r, qd_des, qdd_des_v, qdd_des_a)
        z = np.zeros(7)
        tau_l = self.ctc(self.dyn_l, q_l, qd_l, Q_REST_L, z, z, coriolis=False)

        mr, ml = Float64MultiArray(), Float64MultiArray()
        mr.data, ml.data = tau_r.tolist(), tau_l.tolist()
        self.pub_right.publish(mr)
        self.pub_left.publish(ml)


def main(args=None):
    rclpy.init(args=args)
    node = CTCTask1Node()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
