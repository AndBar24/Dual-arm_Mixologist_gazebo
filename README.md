# 7-DoF Dual-Arm Mixologist Robot — Fondamenti di Robotica (ROS 2 & Gazebo)

Progetto d'esame per **Fondamenti di Robotica** incentrato sulla modellazione, simulazione fisica e controllo del moto di un **robot mixologist dual-arm a 7 DoF** in **ROS 2 Jazzy**, **Gazebo** (`ros2_control` con `effort_controllers`) e **Python**.

Il repository raccoglie la descrizione del modello (`mixologist_description`), il lancio della simulazione in Gazebo e gli script di controllo basati su **Computed Torque Control (CTC)** per i diversi task.

---

## Struttura del progetto

```text
ros2_ws/
├── src/
│   └── mixologist_description/
│       ├── config/               # Configurazioni controller (ros2_control) e parametri
│       ├── launch/               # Launch file (es. spawn_mixologist.launch.py)
│       ├── meshes/               # Mesh / primitive geometriche di collisione e visualizzazione
│       ├── urdf/                 # Descrizione URDF / Xacro del dual-arm 7-DoF
│       ├── CMakeLists.txt
│       └── package.xml
├── scripts/
│   └── ctc_task*.py              # Script Python di controllo CTC per i singoli task
├── build/                        # Generato da colcon build
├── install/                      # Generato da colcon build
└── log/                          # Log di build ed esecuzione colcon
```

---

## Prerequisiti

* **Sistema operativo**: Linux (Ubuntu 24.04 con ROS 2 Jazzy o ambiente VM configurato)
* **Middleware e simulazione**: ROS 2 Jazzy, Gazebo, `ros2_control` / `effort_controllers`
* **Python**: Python 3.x con librerie per calcolo numerico e plotting (`numpy`, `matplotlib`)

---

## Build ed esecuzione

### 1. Compilazione e sourcing del workspace

```bash
cd ~/ros2_ws
rm -rf build/ install/ log/
colcon build --packages-select mixologist_description
source install/setup.bash
```

### 2. Avvio della simulazione su Gazebo

```bash
ros2 launch mixologist_description spawn_mixologist.launch.py
```

### 3. Esecuzione dei controllori CTC sui task

In un terminale (dopo aver fatto il source del workspace con `source ~/ros2_ws/install/setup.bash`), esegui lo script del task desiderato:

```bash
python3 ctc_task*_gazebo.py
```

*(Sostituisci `*` con il numero o nome del task specifico, ad esempio `python3 ctc_task2_gazebo.py`.)*

---

## Note sul controllo e sulla simulazione

* **Controllo in coppia**: leggi di controllo **Computed Torque Control (CTC)** con invio delle coppie calcolate tramite interfacce a sforzo (`effort_controllers`).
* **Simulazione fisica**: validazione dei task in ambiente Gazebo con dinamica dei corpi rigidi, gravità e geometrie di collisione.
