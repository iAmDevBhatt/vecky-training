import sys, psutil
import time
from PySide6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QFrame, QGraphicsDropShadowEffect, QPushButton
)
from PySide6.QtGui import QFont, QColor
from PySide6.QtCore import Qt, QTimer

# Optional: GPU monitoring via GPUtil
try:
    import GPUtil
    gpu_available = True
except ImportError:
    gpu_available = False

class JarvisUI(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Jarvis v2.1")
        self.setGeometry(200, 200, 900, 500)
        self.setStyleSheet("background-color: #0a0f1c; color: #40E0D0;")

        main_layout = QHBoxLayout(self)

        # Sidebar
        sidebar = QFrame()
        sidebar.setStyleSheet("""
            QFrame { background-color: rgba(255,255,255,0.05); border-right: 2px solid #40E0D0; }
            QPushButton { background-color: transparent; color: #40E0D0; font: 12pt Consolas; border: none; padding: 10px; }
            QPushButton:hover { color: white; background-color: rgba(64,224,208,0.2); border-radius: 8px; }
        """)
        sidebar_layout = QVBoxLayout()
        sidebar_layout.addWidget(QPushButton("⚙️ Settings"))
        sidebar_layout.addWidget(QPushButton("🌐 Network"))
        sidebar_layout.addWidget(QPushButton("📊 Logs"))
        sidebar_layout.addWidget(QPushButton("🎥 Media"))
        sidebar_layout.addStretch()
        sidebar.setLayout(sidebar_layout)

        # Main content
        content_layout = QVBoxLayout()

        # Header left-aligned
        self.header = QLabel("👁️ Jarvis Online")
        self.header.setFont(QFont("Consolas", 20, QFont.Weight.Bold))
        self.header.setAlignment(Qt.AlignLeft)
        glow = QGraphicsDropShadowEffect(self)
        glow.setBlurRadius(40)
        glow.setColor(QColor("#40E0D0"))
        glow.setOffset(0)
        self.header.setGraphicsEffect(glow)
        content_layout.addWidget(self.header)

        # Glass panel with tips/activity
        panel = QFrame()
        panel.setStyleSheet("QFrame { background-color: rgba(255,255,255,0.05); border-radius: 15px; border: 1px solid #40E0D0; }")
        panel_layout = QVBoxLayout()
        panel_layout.addWidget(QLabel("💡 Tips:\n- Deploy Docker stack\n- Monitor network traffic\n- Secure VPN tunnel"))
        panel_layout.addWidget(QLabel("📜 Recent Activity:\n- Pi-hole updated\n- Nginx proxy restarted\n- Nextcloud sync error fixed"))
        panel.setLayout(panel_layout)
        content_layout.addWidget(panel)

        # Status panel for CPU/GPU/Token counts
        self.status_panel = QLabel()
        self.status_panel.setFont(QFont("Consolas", 12))
        self.status_panel.setAlignment(Qt.AlignLeft)
        content_layout.addWidget(self.status_panel)

        # Pulsing orb
        self.orb = QLabel("⬤")
        self.orb.setFont(QFont("Consolas", 40))
        self.orb.setAlignment(Qt.AlignCenter)
        content_layout.addWidget(self.orb)

        main_layout.addWidget(sidebar, 1)
        main_layout.addLayout(content_layout, 4)

        # Timers
        self.pulse_value = 0
        self.pulse_direction = 1
        self.timer = QTimer()
        self.timer.timeout.connect(self.pulse)
        self.timer.start(50)

        self.stats_timer = QTimer()
        self.stats_timer.timeout.connect(self.update_stats)
        self.stats_timer.start(1000)  # update every second

        # Token count placeholder
        self.token_count = 0 
        self.last_update_time = time.time()
        self.last_token_count = 0
        self.avg_tokens_per_sec = 0
        self.peak_tokens_per_sec = 0

    def pulse(self):
        self.pulse_value += self.pulse_direction * 5
        if self.pulse_value >= 255 or self.pulse_value <= 0:
            self.pulse_direction *= -1
        color = QColor(64, 224, 208, self.pulse_value)
        self.orb.setStyleSheet(f"color: rgba({color.red()}, {color.green()}, {color.blue()}, {color.alpha()});")

    def update_stats(self):
        cpu = psutil.cpu_percent()
        mem = psutil.virtual_memory().percent
        gpu_info = "GPU: N/A"
        if gpu_available:
            gpus = GPUtil.getGPUs()
            if gpus:
                gpu_info = f"{gpus[0].name}: {gpus[0].load*100:.1f}% VRAM {gpus[0].memoryUsed:.0f}MB/{gpus[0].memoryTotal:.0f}MB"

        # Simulate token usage
        self.token_count += 20  # pretend 20 tokens generated per cycle
        now = time.time()
        elapsed = now - self.last_update_time
        tokens_generated = self.token_count - self.last_token_count
        tokens_per_sec = tokens_generated / elapsed if elapsed > 0 else 0

        # Update averages
        self.avg_tokens_per_sec = (self.avg_tokens_per_sec + tokens_per_sec) / 2
        self.peak_tokens_per_sec = max(self.peak_tokens_per_sec, tokens_per_sec)

        self.last_update_time = now
        self.last_token_count = self.token_count

        self.status_panel.setText(
            f"🖥️ CPU: {cpu}% | 💾 RAM: {mem}% | 🎮 {gpu_info}\n"
            f"🔑 Tokens: {self.token_count} | ⚡ Tokens/sec: {tokens_per_sec:.2f} | "
            f"📈 Avg: {self.avg_tokens_per_sec:.2f} | 🚀 Peak: {self.peak_tokens_per_sec:.2f}"
        )

if __name__ == "__main__":
    app = QApplication(sys.argv)
    ui = JarvisUI()
    ui.show()
    sys.exit(app.exec())
