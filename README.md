# AI-Assisted Robotic System for Standardized Peripheral Nerve Electrophysiological Assessment  

A ROS 2 platform in which a robot arm performs a **median nerve motor conduction study** in a standardized way, while the clinician keeps full control. Computer vision finds the examination sites on the forearm, MoveIt 2 positions the stimulation probe, a force-guided descent keeps the electrode–skin contact constant, signal processing extracts the clinical parameters from the muscle response (CMAP), and a machine-learning model suggests a pattern as decision support.

> **Status:** complete prototype built and tested **in simulation** (Franka Emika Panda, ROS 2 Humble, MoveIt 2), with a first test of the landmark detector on photos of a real arm. The results below are simulation results, not clinical validation.

Presented at the **7th EUGLOH Annual Student Research Conference**, Szeged, 25 November 2026.
Author: **Nasr Eddine Slimani**, Université Paris-Saclay (Université d'Évry). Supervisors: Aymen Bekri (University of Darmstadt), Hamza Belmadani (University of Boumerdes).

<p align="center">
  <img src="docs/images/rviz_scene.png" width="620" alt="Simulated examination room in RViz: Panda robot, seated patient, overhead camera, NCS monitor">
</p>

---

## Contents

1. [What the system does](#1-what-the-system-does)
2. [Architecture](#2-architecture)
3. [Installation and running](#3-installation-and-running)
4. [Mathematical models and algorithms](#4-mathematical-models-and-algorithms)
   - 4.1 [Camera model](#41-pinhole-rgb-d-camera)
   - 4.2 [Parametric forearm and hand model](#42-parametric-forearm-and-hand-model)
   - 4.3 [Simulated RGB-D image](#43-simulated-rgb-d-image-ray-marching)
   - 4.4 [Landmark detection (RGB-D)](#44-anatomical-landmark-detection-rgb-d)
   - 4.5 [Landmark detection on a real arm photo (2-D)](#45-landmark-detection-on-a-real-arm-photo-2-d)
   - 4.6 [Contact force model and force-guided descent](#46-contact-force-model-and-force-guided-descent)
   - 4.7 [CMAP simulator (nerve and muscle physiology)](#47-cmap-simulator)
   - 4.8 [Signal processing and clinical parameters](#48-signal-processing-and-clinical-parameters)
   - 4.9 [Machine-learning classifier](#49-machine-learning-classifier)
   - 4.10 [Realistic patient model (skinning and IK)](#410-realistic-patient-model-skinning-and-inverse-kinematics)
   - 4.11 [Evaluation statistics](#411-evaluation-statistics)
5. [Results (simulation)](#5-results-simulation)
6. [Limitations and future work](#6-limitations-and-future-work)
7. [References](#7-references)

---

## 1. What the system does

The median motor nerve conduction study uses three sites:

| Site | Role | Rule used |
|---|---|---|
| **APB** | active recording electrode over the abductor pollicis brevis (thumb muscle) | on the thenar eminence, about 3.5 cm distal to the wrist crease |
| **Wrist (S1)** | distal stimulation | **8 cm** proximal to the active electrode, slightly radial of the midline |
| **Elbow (S2)** | proximal stimulation | antecubital fossa, medial to the biceps tendon |

From the two responses the system computes the **distal motor latency**, the **CMAP amplitude**, the **forearm conduction velocity** and related measures. These are compared with reference limits, and a classifier suggests one of four patterns: *normal, carpal tunnel, demyelinating, axonal*.

**The clinician stays in control.** Nothing moves before *Start*, every stimulation waits for *Approve*, and *Abort* (Esc) lifts the probe and stops the robot immediately.

<p align="center">
  <img src="docs/images/clinician_gui.png" width="560" alt="Clinician console with controls, contact force, live CMAP waveforms and results">
</p>

---

## 2. Architecture

```mermaid
flowchart LR
    A[Patient / anatomical landmarks] --> B[Computer vision and localization<br/>landmark_node]
    B --> C[ROS 2 / MoveIt 2<br/>robotic positioning<br/>site_motion]
    C --> D[Stimulation and CMAP acquisition<br/>contact_sensor_sim, ncs_acquisition_sim]
    D --> E[Signal processing and AI<br/>ncs_analysis]
    E --> F[Clinician review and approval<br/>clinician_gui]
    F -- Start / Approve / Abort --> C
```

| ROS 2 node | Job |
|---|---|
| `scene_node` | examination room in RViz and MoveIt collision objects: table, patient, chair, camera stand, robot pedestal, NCS equipment |
| `landmark_node` | renders or reads the RGB-D image and publishes the three sites on `/exam/sites` |
| `site_motion` | plans and moves the robot, runs the force-guided descent, waits for approval, enforces the safety limit |
| `contact_sensor_sim` | simulated spring-loaded probe that publishes the contact force on `/probe/wrench` |
| `ncs_acquisition_sim` | supramaximal stimulation and CMAP recording, using the physiological simulator |
| `ncs_analysis` | signal processing, clinical parameters, reference limits and classifier |
| `clinician_gui` | Start / Approve / Abort, live force, waveforms, results table and pattern suggestion |
| `exam_live_viz` | probe and live markers in RViz: active site, stimulation flash, traces on the monitor |

On real hardware, `contact_sensor_sim` is replaced by the Franka's measured external force, `ncs_acquisition_sim` by a clinical EMG system, and the rendered image by a RealSense stream. The rest of the system stays the same.

---

## 3. Installation and running

Requirements: Ubuntu 22.04, ROS 2 Humble, MoveIt 2, Python 3.10 with NumPy, SciPy, OpenCV and matplotlib.

```bash
sudo apt install ros-humble-moveit ros-humble-ros2-control ros-humble-ros2-controllers \
                 python3-opencv python3-scipy python3-matplotlib
mkdir -p ~/nerve_robot_ws/src && cd ~/nerve_robot_ws/src
git clone https://github.com/YOUR-USERNAME/nerve-robot-ncs.git .
cd ~/nerve_robot_ws
colcon build --symlink-install
source install/setup.bash
```

Run a complete examination:

```bash
ros2 launch nerve_robot_bringup exam_scene.launch.py patient:=carpal_tunnel
# patient:= normal | carpal_tunnel | demyelinating | axonal
# approval:=false  runs without clicking Approve
```

Offline tools:

```bash
ros2 run nerve_robot train_classifier      # retrain and evaluate the classifier
ros2 run nerve_robot evaluation_study      # robot vs manual study (figures + results.md)
python3 scripts/detect_real_arm.py photo.jpg out.png [hand_length_cm]   # real-arm photo
cd src/nerve_robot && python3 -m pytest -q test
```

---

## 4. Mathematical models and algorithms

Units: metres, seconds, newtons, millivolts and milliseconds unless stated. The robot base frame has $z$ pointing up. Code references are given as `file.py: function`.

### 4.1 Pinhole RGB-D camera
`vision.py: Camera`

The camera looks straight down from $\mathbf{c} = (p_x, p_y, p_z) = (0.45, 0, 0.85)$ m. Its intrinsics are $f_x = f_y = 525$ px and $(c_x, c_y) = (319.5, 239.5)$, for a 640 × 480 image.

**World → camera frame** (optical axis pointing down):

$$
x_c = x_w - p_x,\qquad y_c = -(y_w - p_y),\qquad z_c = p_z - z_w
$$

**Projection** to pixel coordinates:

$$
u = f_x\,\frac{x_c}{z_c} + c_x,\qquad v = f_y\,\frac{y_c}{z_c} + c_y
$$

**Back-projection** of a pixel $(u, v)$ with measured depth $d$:

$$
\mathbf{x}_c = \Big(\tfrac{(u-c_x)\,d}{f_x},\ \tfrac{(v-c_y)\,d}{f_y},\ d\Big),
\qquad \mathbf{x}_w = \big(x_c + p_x,\ -y_c + p_y,\ p_z - z_c\big)
$$

The **metric size of one pixel** at depth $d$ is $s = d / f_x$ (m/px). This sets the scale of the whole detection.

### 4.2 Parametric forearm and hand model
`vision.py: ForearmModel`

The arm frame has its origin at the centre of the elbow crease, $+x$ pointing to the hand, $+y$ radial (thumb side) and $+z$ up. $L$ is the elbow-to-wrist length.

**Width** (normalised position $\xi = \mathrm{clip}(x/L, 0, 1)$):

$$
w_{\text{fore}}(x) = w_e + (w_w - w_e)\,\xi^{0.8},
\qquad
w(x) = \begin{cases}
w_{\text{fore}}(x) & x \le L\\[2pt]
w_w + (w_p - w_w)\,\mathrm{clip}\!\big(\tfrac{x-L}{0.03},0,1\big) & L < x \le L + \ell_p
\end{cases}
$$

The default values are $w_e = 7.8$ cm, $w_w = 5.6$ cm, palm width $w_p = 8.2$ cm and palm length $\ell_p = 10$ cm. The exponent 0.8 makes the forearm taper faster near the elbow. The palm widens over 3 cm after the crease.

**Thickness**: linear from $t_e = 6.0$ cm to $t_w = 3.8$ cm, and $0.8\,t_w$ over the hand.

**Skin height** above the table is an elliptical cross-section, with $r = y / (w/2)$:

$$
h(x,y) = t(x)\,\sqrt{\max(0,\ 1 - r^2)} \;+\; h_{\text{thenar}}(x,y)
$$

The thenar eminence (APB muscle belly) is a Gaussian bulge 1.2 cm high:

$$
h_{\text{thenar}} = 0.012\,\exp\!\Big[-\Big(\tfrac{x - L - 0.035}{0.022}\Big)^2 - \Big(\tfrac{y - 0.022}{0.015}\Big)^2\Big]
$$

The thumb is a 1.8 cm high strip that leaves the palm at a slope of 0.25.

**Arm → robot base frame.** The arm is rotated by the yaw $\psi$ and shifted to the elbow position $(e_x, e_y)$:

$$
\begin{pmatrix}x_w\\ y_w\end{pmatrix} =
\begin{pmatrix}e_x\\ e_y\end{pmatrix} +
\begin{pmatrix}\cos\psi & -\sin\psi\\ \sin\psi & \cos\psi\end{pmatrix}
\begin{pmatrix}x_a\\ y_a\end{pmatrix},
\qquad z_w = z_{\text{table}} + h(x_a, y_a)
$$

**Ground-truth sites** in the arm frame:

$$
\text{APB} = (L + 0.035,\ 0.022),\quad
\text{Wrist} = (L + 0.035 - 0.080,\ 0.004),\quad
\text{Elbow} = (0.015,\ -0.010)
$$

The wrist site is therefore exactly **8 cm proximal** to the active electrode, as in the standard protocol.

**Random patients** (`random_forearm`) use a global scale $s \sim U(0.9, 1.1)$ applied to every length. The elbow position has a 2 cm SD and the yaw $\psi = 90° + \mathcal{N}(0, 8°)$.

### 4.3 Simulated RGB-D image (ray marching)
`vision.py: render_rgbd`

For each pixel, the ray direction is $(\delta_x, \delta_y) = \big(\tfrac{u-c_x}{f_x}, \tfrac{v-c_y}{f_y}\big)$. The ray is marched downwards in 1.5 mm steps, from 9 cm above the table. At height $z_r$ the ray hits the ground point

$$
(x, y) = \big(p_x + \delta_x (p_z - z_r),\ p_y - \delta_y (p_z - z_r)\big)
$$

The first $z_r$ with $h(x, y) \ge z_r$ is the skin surface. The depth is $d = p_z - z$, plus Gaussian noise $\mathcal{N}(0, 1.5\ \text{mm})$.

The colour image uses a simple slope shading, with the skin colour multiplied by

$$
\text{shade} = \mathrm{clip}\big(1 - 0.35\,\lVert\nabla z\rVert_{\text{mm/px}},\ 0.55,\ 1\big)
$$

plus pixel noise $\mathcal{N}(0, 4)$.

### 4.4 Anatomical landmark detection (RGB-D)
`vision.py: detect_landmarks`

<p align="center"><img src="docs/images/camera_landmarks.jpg" width="620" alt="Simulated camera image with detected APB, wrist and elbow sites"></p>

1. **Skin segmentation.** A pixel is skin when both of these hold:

   $$0 \le H \le 25,\ 40 \le S \le 200,\ V \ge 60 \quad\text{(HSV)}$$
   $$135 \le C_r \le 180,\ 85 \le C_b \le 135 \quad\text{(YCrCb)}$$

   The mask is then cleaned with a morphological opening and closing (7 × 7 ellipse), and the largest contour is kept.

2. **Arm axis by PCA.** With the skin pixels $\mathbf{p}_i$ and their mean $\bar{\mathbf{p}}$, the singular value decomposition of $(\mathbf{p}_i - \bar{\mathbf{p}})$ gives the principal axis $\mathbf{a}$, the first right singular vector. The axis is oriented from the elbow to the hand using the known armrest position, and $\mathbf{n} = (-a_y, a_x)$ is its perpendicular. Every pixel gets axial and lateral coordinates:

   $$s_i = (\mathbf{p}_i - \bar{\mathbf{p}})\cdot\mathbf{a},\qquad t_i = (\mathbf{p}_i - \bar{\mathbf{p}})\cdot\mathbf{n}$$

3. **Width profile.** In each 1-px bin along $s$:

   $$W(s) = \max t - \min t,\qquad C(s) = \tfrac{1}{2}(\max t + \min t)$$

   $W$ is smoothed with a 9-sample moving average.

4. **Wrist crease.** The distal forearm is almost parallel-sided, so a plain $\arg\min W$ would drift towards the elbow. Instead, the crease is the **distal end of the narrow zone**, searched between 55 % and 88 % of the length:

   $$i_w = \max\{\, i \in [0.55N,\ 0.88N] : W(i) \le \min W + 1.5\ \text{px} \,\}$$

5. **Scale** from the depth at the crease: $s = \operatorname{median}(d) / f_x$ m/px.

6. **Thumb (radial) side.** This is the sign of the summed lateral offset of the hand pixels (more than 2 cm distal to the crease) from the wrist centreline:

   $$\sigma = \operatorname{sign}\sum_{\text{hand}} \big(t_i - C(i_w)\big)$$

7. **Sites** are placed with anatomical rules. The site at distance $\Delta$ from the crease and lateral offset $\ell$ is

   $$\mathbf{p}(\Delta, \ell) = \bar{\mathbf{p}} + \mathbf{a}\,\big(s_0 + i_w + \tfrac{\Delta}{s}\big) + \mathbf{n}\,\big(C + \sigma\,\tfrac{\ell}{s}\big)$$

   with APB at $(+3.5,\ +2.2)$ cm, wrist at $(3.5 - 8.0,\ +0.4)$ cm, and the elbow at the proximal end of the contour plus 5.5 cm, $-1.0$ cm lateral. A small along-axis **bias correction** (2.2–4.7 mm, estimated once on a separate calibration set of 40 simulated arms) compensates the systematic proximal placement of the silhouette crease.

8. **3-D position and surface normal.** Each site is back-projected with the median depth of a 5 × 5 window (§4.1). The normal comes from a **least-squares plane fit**: for the back-projected points $\mathbf{X}_k$ in a 13 × 13 window, the normal is the last right singular vector of $(\mathbf{X}_k - \bar{\mathbf{X}})$, the direction of least variance, oriented upwards.

### 4.5 Landmark detection on a real arm photo (2-D)
`scripts/detect_real_arm.py`

<p align="center"><img src="docs/images/real_arm_detection.jpg" width="760" alt="Detected wrist crease, elbow fold, APB, wrist and elbow sites on photos of a real arm"></p>

A phone photo has no depth, so the pipeline above is adapted:

- **Adaptive skin thresholds.** Otsu's method on the red chroma $C_r$ and on the saturation $S$, never below the fixed values: $T_{C_r} = \max(139,\ \text{Otsu}(C_r))$ and $T_S = \max(50,\ 0.9\,\text{Otsu}(S))$. This rejects a wooden table that the fixed thresholds counted as skin.
- **Crease refinement by skin texture.** The skin crease is a line of fine wrinkles. A high-pass image $|I - G_{\sigma=3} * I|$ is sampled across the arm. The crease is moved to the texture peak between the end of the narrow zone and the point where the width exceeds $1.30\,W_{\min}$.
- **Scale from two body lengths.** Hand length (crease to fingertip, 18.5 cm by default, or your own measurement) and forearm length (crease to elbow fold, 26.5 cm) give two independent scales, which are averaged:

  $$k = \tfrac{1}{2}\Big(\tfrac{\text{hand}_{\text{px}}}{18.5} + \tfrac{\text{forearm}_{\text{px}}}{26.5}\Big)\ \text{px/cm}$$

- **Thumb side.** The reach of each outline beyond the wrist centreline is compared 1–5 cm distal to the crease. If the ratio is below 1.2 (thumb lying along the hand), the search band is widened to 10 cm to find the thumb tip.
- **APB lateral position**: 60 % of the thumb-side reach, at most 3 cm, so it stays on the thenar whether the thumb is spread or not: $\ell_{\text{APB}} = \min\big(3,\ 0.6\,r/k\big)$ cm.
- **Wrist site at a true 8 cm.** The APB and wrist sites have different lateral offsets, so the along-axis distance is chosen to make the **straight-line** distance exactly 8 cm (Pythagoras):

  $$\Delta_{\text{along}} = \sqrt{8^2 - (\ell_{\text{APB}} - 0.4)^2}\ \text{cm}$$

- **Elbow fold.** The skin darkens where it enters the cubital fossa. The CIE-Lab lightness $L^*$ is averaged across the central half of the arm and smoothed (21 samples). The fold is the steepest change of $dL^*/ds$ between 18 and 34 cm proximal to the crease. The median nerve site is 1 cm ulnar of the centreline at the fold.

Result on 4 photos: wrist and APB found in 4 of 4, elbow in 3 of 4. The failure was strong window light on the elbow.

### 4.6 Contact force model and force-guided descent
`contact_sensor_sim.py`, `site_motion.py`

**Probe tip position.** The tool rotation is the quaternion $q = (x, y, z, w)$, and the tip lies $\ell = 0.1034 + 0.025$ m along the tool $z$-axis from `panda_link8`. The rotation of a vector $\mathbf{v}$ uses the efficient form of $q\,\mathbf{v}\,q^{-1}$:

$$
\mathbf{t} = 2\,(\mathbf{q}_{xyz} \times \mathbf{v}),\qquad
\mathbf{v}' = \mathbf{v} + w\,\mathbf{t} + \mathbf{q}_{xyz} \times \mathbf{t}
$$

**Spring model of the probe and soft tissue** ($k = 500$ N/m, probe travel 25 mm):

$$
\delta = \mathrm{clip}\big(h_{\text{skin}}(x_t, y_t) - z_t,\ 0,\ 0.025\big),
\qquad
F = k\,\delta + \varepsilon,\quad \varepsilon \sim \mathcal{N}(0,\ 0.05\ \text{N})
$$

**Force-guided descent** (for each site):

1. OMPL plan to 10 cm above the site, with the tool pointing down.
2. Cartesian move to 1 cm above the skin.
3. Descend in steps of $\Delta z = 1$ mm, or 0.5 mm once $F \ge F_{\min} = 0.5$ N, until $F \ge F_{\text{target}} = 2.0$ N. Give up after 25 mm of travel or if $F < 0.75\,F_{\text{target}}$.
4. At a stimulation site, wait for the clinician's **Approve**.
5. Hold for 3 s while monitoring $F$. If $F > F_{\max} = 5$ N, retreat immediately (safety). Samples below $F_{\min}$ count as lost contact.
6. Cartesian retreat.

With $k = 500$ N/m, the 2 N target means about 4 mm of indentation. The achieved contact in simulation is 2.05–2.35 N, with a variation of about ±0.1 N.

### 4.7 CMAP simulator
`ncs/simulator.py`

The compound muscle action potential (CMAP) is the sum of the motor-unit action potentials (MUAPs) of the APB.

**Motor units** (about 120 per patient). Each unit $j$ has its own conduction velocity, amplitude and terminal delay:

$$
v_j \sim \mathcal{N}(\bar v,\ \sigma_v)\cdot \tau_T,\qquad
\tau_T = 1 + 0.03\,(T - 32\,°\text{C}),\qquad
A_j \sim \mathrm{LogNormal}(\ln \bar A,\ 0.45),
$$
$$
\theta_j \in [0.25, 0.85] \ \text{(stimulation threshold, lowest for the fastest axons)}
$$

**Latency** of unit $j$ (distal distance $d_1 = 8$ cm, distal slowing ratio $\rho$, terminal delay $\tau_j$, focal delay at the carpal tunnel $\Delta_{\text{CTS}}$):

$$
\lambda_j^{\text{wrist}} = \frac{d_1}{\rho\,v_j} + \tau_j + \Delta_{\text{CTS}},
\qquad
\lambda_j^{\text{elbow}} = \lambda_j^{\text{wrist}} + \frac{d_2 - d_1}{v_j}
$$

**MUAP template.** A biphasic gamma-like wave, with $k = 3$, $\tau_1 = 0.9$, $\tau_2 = 2.6$ ms and per-unit width $\omega_j$:

$$
g(t) = -\Big(\frac{t'}{k\tau_1}\Big)^{k} e^{\,k - t'/\tau_1} + 0.42\Big(\frac{t'}{k\tau_2}\Big)^{k} e^{\,k - t'/\tau_2},
\qquad t' = t/\omega_j,\ t > 0
$$

**What the robot influences.** These are the recording conditions:

- Stimulation probe offset $d_s$ (mm) from the nerve. The effective current falls with distance:

  $$I_{\text{eff}} = \frac{I}{25\ \text{mA}}\, e^{-(d_s/12)^2}$$

  Unit $j$ is recruited if $\theta_j < I_{\text{eff}}$ and is not blocked.
- Recording electrode offset $d_r$ from the motor point gives the gain $G = e^{-(d_r/25)^2}$ (−15 % at 1 cm). Above 8 mm an initial positive dip is added.
- Contact force sets the electrode–skin quality and the impedance:

  $$q(F) = \mathrm{clip}\Big(\frac{F - 0.5}{2.5},\ 0,\ 1\Big),\qquad Z = 1 + 5\,(1 - q)$$

**Recorded signal** (sampling rate $f_s = 20$ kHz, 20 ms before and 40 ms after the stimulus):

$$
x(t) = \mathrm{clip}\Big(G\sum_{j\ \text{recruited}} A_j\, g(t - \lambda_j) + n(t) + a(t),\ \pm 25\ \text{mV}\Big)
$$

The noise $n(t)$ is white noise ($0.008\,Z$ mV), 50 Hz mains ($0.015\,Z$ mV) and slow drift ($0.03\,Z$ mV). The stimulus artefact is

$$
a(t) = A_{\text{art}}\big(e^{-t/0.2} + 0.04\,e^{-t/0.7}\big),\qquad A_{\text{art}} \propto (6 + 6(1-q))\,I/25
$$

**Pathology profiles**:

| Class | Changes from normal ($\bar v \approx 52$ m/s, 120 units, terminal delay 1.45 ms) |
|---|---|
| Carpal tunnel | focal delay $\Delta_{\text{CTS}} \sim U(0.3, 3.0)$ ms; 60–100 % of units; $\bar v \times U(0.95, 1)$ |
| Demyelinating | $\bar v \sim U(28, 46)$ m/s, larger spread $\sigma_v \sim U(4.5, 6.5)$, $\rho \sim U(0.55, 0.70)$, conduction block of 0–55 % of axons between elbow and wrist, terminal delay about 2.0 ms |
| Axonal | only 15–75 % of the units; $\bar v \times U(0.85, 0.97)$ |

**Supramaximal stimulation.** The current is increased from 5 mA in 5 mA steps until the amplitude changes by less than 5 % (plateau), then multiplied by 1.2, up to a maximum of 50 mA, as clinicians do.

<p align="center"><img src="docs/images/cmap_example.png" width="560" alt="Example of simulated wrist and elbow CMAP responses"></p>

### 4.8 Signal processing and clinical parameters
`ncs/processing.py`

The processing order matters. The artefact is removed before filtering, so that the zero-phase filter does not smear it into the response.

1. **Baseline trend.** A line $k\,n + c$ is fitted by least squares on the pre-stimulus samples and subtracted.
2. **Stimulus artefact.** The tail just after a 1 ms blanking window is fitted with an exponential, $\ln|y| = \ln a + b\,t$, by linear regression ($b < 0$). The fitted tail $\operatorname{sign}(y)\,a\,e^{bt}$ is subtracted, and the blanked window is replaced by a straight line.
3. **Mains interference by least squares.** A notch filter rings for about $Q/f_0$, which is longer than the 45 ms sweep. Instead, the model below is fitted on the response-free pre-stimulus part only, and subtracted from the whole sweep:

   $$y(t) \approx \beta_0 + \beta_1 t + \sum_{h=1}^{3}\big[\alpha_h \sin(2\pi h f_0 t) + \gamma_h \cos(2\pi h f_0 t)\big],\qquad f_0 = 50\ \text{Hz}$$

4. **Low-pass.** A 4th-order Butterworth filter at 5 kHz, applied forwards and backwards (`sosfiltfilt`), so there is no phase and no latency shift.
5. **Baseline statistics.** The mean $\mu$ and SD $\sigma$ of the pre-stimulus window. The baseline-corrected signal is $y_b = y - \mu$.

**Onset (latency).** The negative peak in the search window is $P = \max(-y_b)$.

- **Detection threshold** $\theta = \max(4\sigma,\ 0.05\ \text{mV},\ 0.05\,P)$. The onset is first detected where $y_b < -\theta$ for at least 0.4 ms in a row.
- **Take-off.** The onset is then moved back to where the 0.2 ms-smoothed signal leaves the floor $\max(2\sigma_s,\ 0.02\ \text{mV},\ 0.01\,P)$, at most 3 ms earlier.

**Parameters of one response** ($t_{\text{on}}$ onset, $t_{\text{pk}}$ negative peak, $t_{\text{end}}$ end of the negative phase):

$$
\text{Latency} = t_{\text{on}},\qquad
\text{Amplitude} = -y_b(t_{\text{pk}}),\qquad
\text{Duration} = t_{\text{end}} - t_{\text{on}}
$$
$$
\text{Area} = \int_{t_{\text{on}}}^{t_{\text{end}}} -y_b\,dt \approx \frac{1}{f_s}\sum -y_b[n],\qquad
\text{SNR} = \frac{\text{Amplitude}}{\sigma}
$$

**Study parameters** (wrist = distal, elbow = proximal, $D$ = elbow-to-wrist distance measured by the robot):

$$
\boxed{\ \text{CV} = \frac{D}{t_{\text{on}}^{\text{elbow}} - t_{\text{on}}^{\text{wrist}}}\ }\ \ \text{m/s},
\qquad
\text{Amplitude drop} = 100\Big(1 - \frac{A_{\text{elbow}}}{A_{\text{wrist}}}\Big)\ \%
$$
$$
\text{Area drop} = 100\Big(1 - \frac{\text{Area}_{\text{elbow}}}{\text{Area}_{\text{wrist}}}\Big)\ \%,
\qquad
\text{Dispersion} = \frac{\text{Duration}_{\text{elbow}}}{\text{Duration}_{\text{wrist}}}
$$

The CV is the parameter most sensitive to the distance $D$. An error $\delta D$ gives $\delta \text{CV}/\text{CV} = \delta D / D$, so 2 mm on 23 cm is about 0.9 %, and timing errors add on top of that.

**Reference limits** (abnormal if outside): distal latency > 4.4 ms, amplitude < 4.0 mV, CV < 49 m/s, amplitude drop > 50 % (possible conduction block).

**Quality flags**: `saturated`, `no_response`, `artifact_overlap`, `initial_positivity` (electrode off the motor point), `low_snr` (SNR < 10).

### 4.9 Machine-learning classifier
`ncs/classifier.py`, `train_classifier.py`

**Features** ($d = 9$): distal latency, wrist amplitude, elbow amplitude, CV, amplitude drop, area drop, duration ratio, wrist duration, wrist area. Missing values are replaced by the training median, and each feature is standardised: $z = (x - \mu)/\sigma$.

**Model.** Multinomial logistic regression (softmax) over $K = 4$ classes, with $W \in \mathbb{R}^{d\times K}$ and $\mathbf{b} \in \mathbb{R}^K$:

$$
P(y = k \mid \mathbf{z}) = \frac{e^{\,\mathbf{z}^\top \mathbf{w}_k + b_k}}{\sum_{j=1}^{K} e^{\,\mathbf{z}^\top \mathbf{w}_j + b_j}}
$$

**Loss.** Cross-entropy with L2 regularisation ($\lambda = 0.01$), with one-hot labels $Y$:

$$
\mathcal{L} = -\frac{1}{n}\sum_{i=1}^{n}\sum_{k=1}^{K} Y_{ik}\ln P_{ik} + \frac{\lambda}{2}\lVert W\rVert^2
$$

**Training.** Full-batch gradient descent, with learning rate $\eta = 0.2$, 1500 epochs and $W_0 \sim \mathcal{N}(0, 0.01)$:

$$
G = \frac{1}{n}(P - Y),\qquad
W \leftarrow W - \eta\,(Z^\top G + \lambda W),\qquad
\mathbf{b} \leftarrow \mathbf{b} - \eta\,\textstyle\sum_i G_i
$$

**Explanation.** The contribution of feature $i$ to the predicted class $\hat k$ is $c_i = z_i\,W_{i\hat k}$. The three largest $|c_i|$ are shown in the GUI.

**Data.** 300 simulated patients per class for training (seed 100) and 150 per class for testing (seed 200, unseen patients). Each simulated study varies the patient, the arm length (segment 16–25 cm, distal distance 7.5–8.5 cm), the stimulus intensity (28–40 mA), the probe and electrode placement errors ($|\mathcal{N}(0, 2.5\ \text{mm})|$) and the contact force (1.5–3 N).

**Result on the 600 test patients: 95.0 % accuracy**, against 69.8 % for the reference-limit rules alone.

| true \ predicted | normal | carpal tunnel | demyelinating | axonal |
|---|---|---|---|---|
| normal | **139** | 0 | 0 | 11 |
| carpal tunnel | 6 | **137** | 0 | 7 |
| demyelinating | 0 | 1 | **148** | 1 |
| axonal | 4 | 0 | 0 | **146** |

<p align="center"><img src="docs/images/classifier_evaluation.png" width="720" alt="Confusion matrices of the classifier and of the reference-limit rules"></p>

This is decision support only, trained on simulated data, so the 95 % is optimistic for real patients.

### 4.10 Realistic patient model (skinning and inverse kinematics)
`patient_mesh.py`, `dae_skin.py`

The RViz patient is a MakeHuman (CC0) model exported as Collada. It is posed with NumPy only.

**Axis–angle rotation (Rodrigues).** With $K$ the cross-product matrix of the unit axis $\mathbf{a}$:

$$
R(\mathbf{a}, \theta) = I + \sin\theta\,K + (1 - \cos\theta)\,K^2
$$

**Aiming a bone.** The rotation takes the rest direction $\mathbf{d}$ to the target direction $\mathbf{d}'$, while a secondary axis $\mathbf{s}$ (for example the palm normal) goes to $\mathbf{s}'$. Each pair is turned into an orthonormal frame by Gram–Schmidt:

$$
F(\mathbf{d}, \mathbf{s}) = \big[\hat{\mathbf{d}},\ \hat{\mathbf{s}}_\perp,\ \hat{\mathbf{d}}\times\hat{\mathbf{s}}_\perp\big],\qquad
R = F(\mathbf{d}', \mathbf{s}')\,F(\mathbf{d}, \mathbf{s})^\top
$$

**Stretch along a bone** (to fit the forearm length to the model the robot examines):

$$
S = I + (\sigma - 1)\,\hat{\mathbf{d}}\hat{\mathbf{d}}^\top
$$

**Two-bone inverse kinematics** (hip–knee–ankle, using the law of cosines). For a root $A$, target $C$, bone lengths $a$ and $b$, and distance $L = \lVert C - A\rVert$:

$$
x = \frac{a^2 - b^2 + L^2}{2L},\qquad h = \sqrt{a^2 - x^2},\qquad
B = A + x\,\hat{\mathbf{u}} + h\,\hat{\mathbf{n}}
$$

Here $\hat{\mathbf{u}} = (C - A)/L$, and $\hat{\mathbf{n}}$ is the bend direction made orthogonal to $\hat{\mathbf{u}}$.

**Linear-blend skinning.** Each vertex $\mathbf{x}$ follows up to 4 bones $j$, with weights $w_j$ that sum to 1:

$$
\mathbf{x}' = \sum_j w_j\,\big(\mathbf{p}'_j + R_j S_j\,(\mathbf{x} - \mathbf{q}_j)\big)
$$

$\mathbf{q}_j$ is the rest joint position and $\mathbf{p}'_j$ the posed position from forward kinematics.

**Posture search.** The hips are clamped so the knees clear the table legs. The forward lean is then searched over 0–40° (161 steps), to bring the left shoulder closest to the examined elbow.

**Fit to the examined arm.** Along the forearm, the mesh height is scaled slice by slice so that its top surface matches $h(x, 0)$ of §4.2. The scale factor is clipped to $[0.55, 1.15]$ and smoothed. It blends out over the elbow, and is applied only above the table, so the legs are not affected.

### 4.11 Evaluation statistics
`evaluation_study.py`

There are 20 simulated patients (5 per class) × 5 sessions. Between sessions the patient repositions the arm: the elbow moves by $\mathcal{N}(0, 5\ \text{mm})$ and the arm rotates by $\mathcal{N}(0, 2°)$. Every exam is compared with an **ideal reference exam** of the same patient: exact sites, noise-free signal, exact distances.

| Condition | Sites | Contact force | Distance $D$ |
|---|---|---|---|
| Robot | camera pipeline (§4.4) + robot repeatability $\mathcal{N}(0, 0.1\ \text{mm})$ | $\mathcal{N}(2.1, 0.1)$ N | from the robot's own positions |
| Manual $X$ mm | true site + $\mathcal{N}(0, X)$ per horizontal axis, $X \in \{3, 6, 10\}$ (simulated) | $U(1, 4)$ N | tape measure, SD 2.1 mm (Landau et al. 2003) |

**Positioning error** (horizontal): $e = \sqrt{(x - x^\ast)^2 + (y - y^\ast)^2}$.

**Within-patient coefficient of variation** over the $k$ sessions, averaged over patients:

$$
\text{CV}_{\text{within}} = \frac{1}{n}\sum_{p=1}^{n}\frac{s_p}{|\bar{x}_p|}\times 100\ \%
$$

**ICC(1,1)**, one-way random effects ($n$ patients × $k$ sessions):

$$
\text{MS}_B = k\,\operatorname{Var}(\bar{x}_p),\qquad
\text{MS}_W = \frac{1}{n}\sum_p s_p^2,\qquad
\text{ICC}(1,1) = \frac{\text{MS}_B - \text{MS}_W}{\text{MS}_B + (k-1)\,\text{MS}_W}
$$

**Bland–Altman agreement** with the reference: bias $\bar\Delta$ and limits of agreement $\bar\Delta \pm 1.96\,s_\Delta$.

---

## 5. Results (simulation)

All values come from `evaluation_study` (20 patients × 5 sessions = 100 exams per condition) and `train_classifier`. **Manual placement errors are simulated assumptions, not measurements of clinicians.**

**Positioning error** (mean / 95th percentile, mm):

| Condition | APB | Wrist | Elbow | Failed |
|---|---|---|---|---|
| **Robot** | **1.8 / 3.8** | **2.1 / 3.9** | **1.9 / 4.5** | 0 / 100 |
| Manual 3 mm | 3.9 / 7.1 | 4.0 / 7.3 | 4.0 / 7.0 | 0 / 100 |
| Manual 6 mm | 7.2 / 14.0 | 7.4 / 16.4 | 7.9 / 15.7 | 0 / 100 |
| Manual 10 mm | 13.5 / 26.4 | 12.3 / 21.7 | 12.8 / 25.7 | 0 / 100 |

**Repeatability over sessions** (within-patient CV %; ICC):

| Condition | Distal latency | Amplitude | Conduction velocity |
|---|---|---|---|
| **Robot** | **0.8 %; 0.996** | **0.4 %; 1.000** | 2.1 %; 0.941 |
| Manual 3 mm | 2.8 %; 0.969 | 2.4 %; 0.995 | 2.1 %; 0.943 |
| Manual 6 mm | 4.4 %; 0.920 | 21.0 %; 0.686 | 3.5 %; 0.754 |
| Manual 10 mm | 7.4 %; 0.761 | 49.9 %; 0.411 | 2.4 %; 0.572 |

**Critical finding: the robot did not improve the conduction velocity** (2.1 % for both the robot and careful 3 mm manual placement). The CV depends on a *difference* of two latencies, divided by a distance. Latency jitter and onset detection dominate its error, not the 2 mm positioning gain. This agrees with Landau et al. (2003), who found that latency errors dominate the CV error.

**Contact force vs signal quality:** baseline noise falls from 32 µV at 0.5 N to 16 µV at 2 N and 5 µV at 3 N. Onsets that are off by more than 0.3 ms fall from about 3 % to 0 %.

<p align="center">
  <img src="docs/images/fig_A_positioning.png" width="48%" alt="Positioning error, robot vs manual">
  <img src="docs/images/fig_E_force.png" width="45%" alt="Contact force vs signal quality">
</p>
<p align="center"><img src="docs/images/fig_BC_accuracy_repeatability.png" width="90%" alt="Measurement error and repeatability"></p>

One full examination of the three sites takes **about 60 s** in simulation.

---

## 6. Limitations and future work

**Limitations**
- Everything except the photo-based landmark test is simulated: the robot, the force sensor, the nerve and muscle signals, and the manual comparison.
- The classifier is trained and tested on simulated patients, so real performance is unknown.
- Phone images have no depth, so the scale is estimated from average body lengths.
- Only the median motor study is implemented.

**Future work**
- Test the real Franka robot on a phantom arm.
- Use a depth camera (RealSense) for 3-D landmark localization on real arms.
- Connect a clinical EMG system and compare with an experienced clinician.

**Future challenges**
- Clinical validation on real patients.
- Variability of anatomy and skin between patients.
- Patient safety and regulatory approval of a medical robot.

---

## 7. References

1. F. Hug, "Consensus for experimental design in electromyography (CEDE) project: Electrode selection matrix," *Journal of Electromyography and Kinesiology*, 48, 128–144, 2019. doi:10.1016/j.jelekin.2019.07.008
2. G. Sampogna, E. Montanari, M. Spinelli, "Computer-Assisted Lead Placement for Peripheral Nerve Evaluation Test in a Candidate for Sacral Neuromodulation," *International Neurourology Journal*, 24(4), 382–386, 2020. doi:10.5213/inj.2040096.048
3. M. R. Tannemaat, M. Kefalas, V. J. G. Geraedts, et al., "Distinguishing normal, neuropathic and myopathic EMG with an automated machine learning approach," *Clinical Neurophysiology*, 146, 49–54, 2023. doi:10.1016/j.clinph.2022.11.019
4. M. Taha, S. Huang, X. Wang, A. Subasi, J. A. Morren, "Electromyography Signal Classification With Artificial Intelligence for Detection of Neuromuscular Disorders Using a Large Clinically-Acquired Database," *Muscle & Nerve*, 73(2), 319–328, 2026. doi:10.1002/mus.70087
5. M. E. Landau et al., *Muscle & Nerve*, 2003: inter-examiner variability of forearm segment measurement (212.6 ± 2.1 mm, 20 electromyographers).

---

**Contact:** Nasr Eddine Slimani · nasreddine.slimani@etud.univ-evry.fr

The patient model is generated with MakeHuman (CC0). The Panda description and MoveIt configuration come from `moveit_resources` (BSD-3-Clause).
