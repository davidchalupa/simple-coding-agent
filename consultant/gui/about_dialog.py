from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QVBoxLayout, QPushButton, QLabel, QDialog


def get_version():
    try:
        from pathlib import Path

        script_dir = Path(__file__).resolve().parent
        repo_root = script_dir.parent.parent

        version_file_path = repo_root / "VERSION"
        if version_file_path.exists():
            with open(version_file_path, 'r') as f:
                return f.read().strip()
        else:
            return "unknown"
    except Exception:
        return "unknown"


class AboutDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("About Coding Consultant")
        self.setMinimumSize(400, 250)

        layout = QVBoxLayout(self)

        # Logo/Icon area (optional - can use QLabel with pixmap or just text)
        logo_label = QLabel()
        logo_label.setText(f"""
🤖
Coding Consultant
Version {get_version()}
        """)
        logo_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        logo_label.setStyleSheet("font-size: 24px; font-weight: bold; padding: 10px; color: #606040;")
        layout.addWidget(logo_label)

        # Description text
        desc_text = QLabel("""
            <b>Features:</b><br/>
            • Read-only code analysis and support for code modifications<br/>
            • Multi-model support (Code & Think modes)<br/>
            • Workflow preparation and replay<br/><br/>
        David Chalupa, 2026
        """)
        desc_text.setWordWrap(True)
        desc_text.setStyleSheet("font-size: 12px; color: #858585; padding: 0 10px;")
        layout.addWidget(desc_text)

        # Close button
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        layout.addWidget(close_btn, alignment=Qt.AlignmentFlag.AlignCenter)

    def show_about_dialog(self):
        """Opens the About dialog."""
        dialog = AboutDialog(self)
        dialog.exec()
