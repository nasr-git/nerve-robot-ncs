"""Clinician GUI for the robot-assisted median nerve conduction study.

The clinician stays in control:
  * Start               begins the examination (robot moves only after this)
  * Approve stimulation enabled only when the robot holds the probe on a
                        stimulation site and waits; nothing is stimulated before
  * ABORT (or Esc key)  stops the robot at any time, lifts the probe, goes home

Displays the exam state, the live probe contact force, the progress log, the
CMAP traces (wrist / elbow) with onset and peak, and the study results compared
with reference limits. Results are decision support: the clinician interprets.

Topics:
  publishes  /exam/command  (std_msgs/String)  start | approve | abort
  subscribes /exam/state, /exam/status, /ncs/trace, /ncs/results (std_msgs/String)
             /probe/wrench (geometry_msgs/WrenchStamped)
"""

import json
import math
import signal
import sys
import threading

import numpy as np
import rclpy
from geometry_msgs.msg import WrenchStamped
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import String

from nerve_robot.ncs.processing import REFERENCE_LIMITS, analyze_cmap

# --------------------------------------------------------------------------
# Pure helpers (no Qt, unit-testable)
# --------------------------------------------------------------------------

FORCE_MIN, FORCE_TARGET, FORCE_MAX = 0.5, 2.0, 5.0

STATE_STYLE = {
    "idle": ("READY", "#475569"),
    "running": ("EXAM IN PROGRESS", "#2563eb"),
    "awaiting_approval": ("WAITING FOR YOUR APPROVAL", "#d97706"),
    "aborting": ("ABORTING", "#dc2626"),
    "finished": ("EXAM FINISHED", "#16a34a"),
    "offline": ("ROBOT NOT CONNECTED", "#6b7280"),
}


def force_level(f):
    """Classify a contact force for display."""
    if f is None:
        return "none", "#9ca3af"
    if f < FORCE_MIN:
        return "no contact", "#9ca3af"
    if f < 0.75 * FORCE_TARGET:
        return "light contact", "#d97706"
    if f <= FORCE_MAX:
        return "good contact", "#16a34a"
    return "TOO HIGH", "#dc2626"


def fmt(v, unit, digits=2):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "n/a"
    return f"{v:.{digits}f} {unit}"


def study_rows(res, lim=REFERENCE_LIMITS):
    """Rows (parameter, value, normal range, abnormal?) for the results table."""
    def bad(cond):
        return bool(cond) if cond is not None else False
    dml = res.get("distal_latency_ms")
    amp_w = res.get("distal_amplitude_mv")
    amp_e = res.get("proximal_amplitude_mv")
    cv = res.get("cv_m_s")
    drop = res.get("area_drop_pct")
    seg = res.get("segment_distance_m")
    return [
        ("Distal motor latency", fmt(dml, "ms"), f"<= {lim['distal_latency_ms_max']} ms",
         bad(dml is not None and dml > lim["distal_latency_ms_max"])),
        ("CMAP amplitude, wrist", fmt(amp_w, "mV"), f">= {lim['amplitude_mv_min']} mV",
         bad(amp_w is not None and amp_w < lim["amplitude_mv_min"])),
        ("CMAP amplitude, elbow", fmt(amp_e, "mV"), "", False),
        ("Elbow-wrist distance (robot)", fmt(seg * 100 if seg is not None else None, "cm", 1), "", False),
        ("Conduction velocity", fmt(cv, "m/s", 1), f">= {lim['cv_ms_min']} m/s",
         bad(cv is not None and cv < lim["cv_ms_min"])),
        ("Area drop elbow vs wrist", fmt(drop, "%", 1), f"<= {lim['amp_drop_pct_max']} %",
         bad(drop is not None and drop > lim["amp_drop_pct_max"])),
    ]


PATTERN_NAMES = {"normal": "Normal", "carpal_tunnel": "Carpal tunnel (focal wrist)",
                 "demyelinating": "Demyelinating", "axonal": "Axonal"}


def pattern_lines(classification):
    """(name, percent) sorted by probability, plus a text on what drove it."""
    if not classification:
        return [], ""
    probs = sorted(classification["probabilities"].items(), key=lambda kv: -kv[1])
    rows = [(PATTERN_NAMES.get(k, k), int(round(v * 100))) for k, v in probs]
    feats = classification.get("top_features") or []
    pro = [name for name, c in feats if c > 0]
    con = [name for name, c in feats if c <= 0]
    parts = []
    if pro:
        parts.append("supported by: " + ", ".join(pro))
    if con:
        parts.append("against: " + ", ".join(con))
    return rows, ("Main values behind the suggestion, " + "; ".join(parts)) if parts else ""


def trace_for_display(d):
    """Filtered trace (negative up) and its features from a /ncs/trace message."""
    x = np.asarray(d["signal_mv"], float)
    feat, y = analyze_cmap(x, d["fs"], d["stim_index"], d["site"], return_filtered=True)
    t = (np.arange(x.size) - d["stim_index"]) / d["fs"] * 1000.0
    return t, -y, feat


# --------------------------------------------------------------------------
# ROS side
# --------------------------------------------------------------------------

class GuiNode(Node):
    def __init__(self):
        super().__init__("clinician_gui")
        self.cmd_pub = self.create_publisher(String, "/exam/command", 10)
        self.force = None
        self.callbacks = {}
        for topic in ("/exam/state", "/exam/status", "/ncs/trace", "/ncs/results"):
            self.create_subscription(String, topic, self._make_cb(topic), 10)
        self.create_subscription(WrenchStamped, "/probe/wrench", self._on_wrench, 10)

    def _make_cb(self, topic):
        def cb(msg):
            fn = self.callbacks.get(topic)
            if fn:
                fn(msg.data)
        return cb

    def _on_wrench(self, msg):
        self.force = msg.wrench.force.z

    def send(self, cmd):
        self.cmd_pub.publish(String(data=cmd))
        self.get_logger().info(f"Clinician command: {cmd}")


# --------------------------------------------------------------------------
# Qt side
# --------------------------------------------------------------------------

def build_window(node):
    from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
    from matplotlib.figure import Figure
    from python_qt_binding.QtCore import QObject, Qt, QTimer, Signal
    from python_qt_binding.QtGui import QColor, QFont, QKeySequence
    from python_qt_binding.QtWidgets import (QFrame, QHBoxLayout, QHeaderView, QLabel,
                                             QMainWindow, QPlainTextEdit, QProgressBar,
                                             QPushButton, QShortcut, QTableWidget,
                                             QTableWidgetItem, QVBoxLayout, QWidget)

    class Bridge(QObject):
        """Carries ROS callbacks (background thread) into the Qt thread."""
        state = Signal(str)
        status = Signal(str)
        trace = Signal(str)
        result = Signal(str)

    class Window(QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("Robot-assisted median nerve conduction study, clinician console")
            self.resize(1280, 820)
            self.state = "offline"
            self.last_state_time = 0.0

            self.bridge = Bridge()
            self.bridge.state.connect(self.on_state)
            self.bridge.status.connect(self.on_status)
            self.bridge.trace.connect(self.on_trace)
            self.bridge.result.connect(self.on_result)
            node.callbacks = {
                "/exam/state": self.bridge.state.emit,
                "/exam/status": self.bridge.status.emit,
                "/ncs/trace": self.bridge.trace.emit,
                "/ncs/results": self.bridge.result.emit,
            }

            root = QWidget()
            self.setCentralWidget(root)
            main = QHBoxLayout(root)

            # ---------------- left column: control
            left = QVBoxLayout()
            main.addLayout(left, 0)

            self.state_label = QLabel()
            self.state_label.setAlignment(Qt.AlignCenter)
            self.state_label.setMinimumWidth(360)
            self.state_label.setMinimumHeight(70)
            f = QFont()
            f.setPointSize(15)
            f.setBold(True)
            self.state_label.setFont(f)
            left.addWidget(self.state_label)
            self.site_label = QLabel("")
            self.site_label.setAlignment(Qt.AlignCenter)
            self.site_label.setWordWrap(True)
            left.addWidget(self.site_label)

            self.btn_start = self._button("Start examination", "#16a34a")
            self.btn_approve = self._button("Approve stimulation", "#d97706")
            self.btn_abort = self._button("ABORT  (Esc)", "#dc2626", height=70)
            self.btn_start.clicked.connect(lambda: self.command("start"))
            self.btn_approve.clicked.connect(lambda: self.command("approve"))
            self.btn_abort.clicked.connect(lambda: self.command("abort"))
            for b in (self.btn_start, self.btn_approve, self.btn_abort):
                left.addWidget(b)
            QShortcut(QKeySequence(Qt.Key_Escape), self, activated=lambda: self.command("abort"))

            left.addWidget(self._line())
            left.addWidget(QLabel("<b>Probe contact force</b>"))
            self.force_bar = QProgressBar()
            self.force_bar.setRange(0, 600)          # 0..6 N, 0.01 N resolution
            self.force_bar.setTextVisible(False)
            self.force_bar.setMinimumHeight(26)
            left.addWidget(self.force_bar)
            self.force_label = QLabel("n/a")
            fl = QFont()
            fl.setPointSize(13)
            self.force_label.setFont(fl)
            left.addWidget(self.force_label)
            left.addWidget(QLabel(f"target {FORCE_TARGET:.1f} N, contact lost < {FORCE_MIN:.1f} N, "
                                  f"safety limit {FORCE_MAX:.1f} N"))

            left.addWidget(self._line())
            left.addWidget(QLabel("<b>Examination log</b>"))
            self.log = QPlainTextEdit()
            self.log.setReadOnly(True)
            self.log.setMaximumBlockCount(500)
            left.addWidget(self.log, 1)

            # ---------------- right column: signals + results
            right = QVBoxLayout()
            main.addLayout(right, 1)
            self.fig = Figure(figsize=(7, 5), tight_layout=True)
            self.canvas = FigureCanvasQTAgg(self.fig)
            self.ax = {"wrist": self.fig.add_subplot(2, 1, 1),
                       "elbow": self.fig.add_subplot(2, 1, 2)}
            right.addWidget(self.canvas, 3)

            self.table = QTableWidget(6, 4)
            self.table.setHorizontalHeaderLabels(["Parameter", "Value", "Normal", "Status"])
            self.table.verticalHeader().setVisible(False)
            hdr = self.table.horizontalHeader()
            hdr.setSectionResizeMode(QHeaderView.Stretch)
            hdr.setSectionResizeMode(0, QHeaderView.ResizeToContents)   # full parameter names
            self.table.setEditTriggers(QTableWidget.NoEditTriggers)
            right.addWidget(self.table, 2)
            self.interp = QLabel("")
            self.interp.setWordWrap(True)
            fi = QFont()
            fi.setPointSize(12)
            fi.setBold(True)
            self.interp.setFont(fi)
            right.addWidget(self.interp)

            # ---- pattern suggestion from the classifier
            self.pattern_title = QLabel("<b>Pattern suggestion (machine learning, decision support)</b>")
            right.addWidget(self.pattern_title)
            self.pattern_rows = []
            for _ in range(4):
                row = QHBoxLayout()
                name = QLabel("")
                name.setMinimumWidth(230)
                bar = QProgressBar()
                bar.setRange(0, 100)
                bar.setFormat("%p %")
                bar.setMaximumHeight(18)
                row.addWidget(name)
                row.addWidget(bar, 1)
                right.addLayout(row)
                self.pattern_rows.append((name, bar))
            self.pattern_why = QLabel("")
            self.pattern_why.setWordWrap(True)
            self.pattern_why.setStyleSheet("color: #374151;")
            right.addWidget(self.pattern_why)

            note = QLabel("Decision support only: values and the pattern suggestion are computed "
                          "automatically and must be reviewed by the clinician. Recordings are "
                          "simulated and the classifier is trained on simulated studies.")
            note.setWordWrap(True)
            note.setStyleSheet("color: #6b7280;")
            right.addWidget(note)

            self.clear_results()
            self.apply_state("offline", None, "")

            self.timer = QTimer(self)
            self.timer.timeout.connect(self.tick)
            self.timer.start(100)

        # ---------- widgets
        @staticmethod
        def _button(text, color, height=52):
            b = QPushButton(text)
            b.setMinimumHeight(height)
            fb = QFont()
            fb.setPointSize(13)
            fb.setBold(True)
            b.setFont(fb)
            b.setStyleSheet(
                f"QPushButton {{ background: {color}; color: white; border-radius: 6px; }}"
                "QPushButton:disabled { background: #d1d5db; color: #6b7280; }")
            return b

        @staticmethod
        def _line():
            ln = QFrame()
            ln.setFrameShape(QFrame.HLine)
            return ln

        # ---------- actions
        def command(self, cmd):
            if cmd == "abort" and self.state not in ("running", "awaiting_approval"):
                return
            node.send(cmd)
            self.append_log(f">>> clinician: {cmd.upper()}")
            if cmd == "start":
                self.clear_results()

        def append_log(self, text):
            self.log.appendPlainText(text)
            bar = self.log.verticalScrollBar()
            bar.setValue(bar.maximum())          # always show the latest line

        # ---------- state
        def apply_state(self, state, site, message):
            self.state = state
            text, color = STATE_STYLE.get(state, (state.upper(), "#475569"))
            self.state_label.setText(text)
            self.state_label.setStyleSheet(
                f"background: {color}; color: white; border-radius: 8px; padding: 6px;")
            self.site_label.setText(message or (f"site: {site}" if site else ""))
            self.btn_start.setEnabled(state in ("idle", "finished"))
            self.btn_approve.setEnabled(state == "awaiting_approval")
            self.btn_abort.setEnabled(state in ("running", "awaiting_approval"))

        def on_state(self, data):
            import time
            d = json.loads(data)
            self.last_state_time = time.time()
            changed = d["state"] != self.state
            self.apply_state(d["state"], d.get("site"), d.get("message", ""))
            if changed and d["state"] == "awaiting_approval":
                QApplication_beep()

        def on_status(self, text):
            self.append_log(text)

        # ---------- live force + connection watchdog
        def tick(self):
            import time
            f = node.force
            level, color = force_level(f)
            self.force_bar.setValue(int(min(max(f or 0.0, 0.0), 6.0) * 100))
            self.force_bar.setStyleSheet(f"QProgressBar::chunk {{ background: {color}; }}")
            self.force_label.setText("n/a" if f is None else f"{f:.2f} N   ({level})")
            if self.state != "offline" and time.time() - self.last_state_time > 3.0:
                self.apply_state("offline", None, "no state from site_motion for 3 s")

        # ---------- signals and results
        def clear_results(self):
            for site, ax in self.ax.items():
                ax.clear()
                ax.set_title(f"{site.capitalize()} stimulation", loc="left", fontsize=10)
                ax.set_ylabel("mV (neg. up)")
                ax.set_xlim(-2, 30)
                ax.axhline(0, color="#999", lw=0.6)
                ax.text(0.5, 0.5, "waiting for recording", transform=ax.transAxes,
                        ha="center", va="center", color="#9ca3af")
            self.ax["elbow"].set_xlabel("time after stimulus (ms)")
            self.canvas.draw_idle()
            for r in range(self.table.rowCount()):
                for c in range(4):
                    self.table.setItem(r, c, QTableWidgetItem(""))
            self.interp.setText("")
            for name, bar in self.pattern_rows:
                name.setText("")
                bar.setValue(0)
                bar.setStyleSheet("")
            self.pattern_why.setText("")

        def on_trace(self, data):
            d = json.loads(data)
            site = d["site"]
            if site not in self.ax:
                return
            try:
                t, y, feat = trace_for_display(d)
            except Exception as e:  # noqa: BLE001
                self.append_log(f"could not display {site} trace: {e}")
                return
            ax = self.ax[site]
            ax.clear()
            color = "#d97706" if site == "wrist" else "#2563eb"
            ax.plot(t, y, color=color, lw=1.2)
            ax.axhline(0, color="#999", lw=0.6)
            if feat.ok:
                ax.axvline(feat.onset_ms, color="#16a34a", ls="--", lw=1)
                ax.plot(feat.neg_peak_ms, feat.amplitude_mv, "v", color="#dc2626")
                ax.text(feat.onset_ms + 0.4, feat.amplitude_mv * 0.85,
                        f"onset {feat.onset_ms:.2f} ms\namp {feat.amplitude_mv:.2f} mV", fontsize=9)
            ax.set_title(f"{site.capitalize()} stimulation, {d['intensity_ma']:.0f} mA, "
                         f"contact {d['contact_force_n']:.2f} N", loc="left", fontsize=10)
            ax.set_ylabel("mV (neg. up)")
            ax.set_xlim(-2, 30)
            if site == "elbow":
                ax.set_xlabel("time after stimulus (ms)")
            self.canvas.draw_idle()
            if feat.flags:
                self.append_log(f"[{site}] signal quality flags: {', '.join(feat.flags)}")

        def on_result(self, data):
            d = json.loads(data)
            if d.get("type") != "study":
                return
            for r, (name, value, normal, abnormal) in enumerate(study_rows(d)):
                items = [QTableWidgetItem(name), QTableWidgetItem(value), QTableWidgetItem(normal),
                         QTableWidgetItem("ABNORMAL" if abnormal else ("normal" if normal else ""))]
                for c, it in enumerate(items):
                    if abnormal:
                        it.setBackground(QColor("#fee2e2"))
                    self.table.setItem(r, c, it)
            abn = d.get("abnormal") or []
            if abn:
                self.interp.setText("Findings: " + "; ".join(abn))
                self.interp.setStyleSheet("color: #b91c1c;")
            else:
                self.interp.setText("All measured values within reference limits")
                self.interp.setStyleSheet("color: #15803d;")
            rows, why = pattern_lines(d.get("classification"))
            for i, (name, bar) in enumerate(self.pattern_rows):
                if i < len(rows):
                    name.setText(("<b>" + rows[i][0] + "</b>") if i == 0 else rows[i][0])
                    bar.setValue(rows[i][1])
                    color = "#7c3aed" if i == 0 else "#c4b5fd"
                    bar.setStyleSheet(f"QProgressBar::chunk {{ background: {color}; }}")
            self.pattern_why.setText(why)
            if rows:
                self.append_log(f"Pattern suggestion: {rows[0][0]} ({rows[0][1]} %)")
            if d.get("folder"):
                self.append_log(f"Study saved in {d['folder']}")

    def QApplication_beep():
        from python_qt_binding.QtWidgets import QApplication
        QApplication.beep()

    return Window()


def main(args=None):
    rclpy.init(args=args)
    node = GuiNode()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    spin = threading.Thread(target=executor.spin, daemon=True)
    spin.start()

    from python_qt_binding.QtCore import QTimer
    from python_qt_binding.QtWidgets import QApplication
    app = QApplication(sys.argv)
    win = build_window(node)
    win.show()
    # let Ctrl+C in the terminal close the window
    signal.signal(signal.SIGINT, lambda *_: app.quit())
    keepalive = QTimer()
    keepalive.timeout.connect(lambda: None)
    keepalive.start(200)
    code = app.exec_()

    executor.shutdown()
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
    sys.exit(code)


if __name__ == "__main__":
    main()
