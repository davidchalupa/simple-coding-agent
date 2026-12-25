import os
import json
from PyQt6.QtCore import Qt, QUrl, QTimer
from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout,
    QHBoxLayout, QTextEdit, QPushButton, QLabel, QLineEdit, QApplication, QFileDialog, QDialog
)
from PyQt6.QtWebEngineWidgets import QWebEngineView

from consultant.gui.consultant_worker import ConsultantWorker, PrepareWorker
from consultant.system_prompt_builder import build_consultant_system_prompt, build_diagnose_system_prompt
from model_registry import MODEL_REGISTRY
from common.model_switcher import ModelSwitcher
from common.context_hygiene_utils import get_token_footer


class StatsDialog(QDialog):
    def __init__(self, state, switcher, parent=None):
        super().__init__(parent)
        self.state = state
        self.switcher = switcher

        self.setWindowTitle("📊 Statistics & Context Hygiene")
        self.setMinimumSize(500, 400)

        layout = QVBoxLayout(self)

        # Stats content area with scrollable text
        self.stats_text = QTextEdit()
        self.stats_text.setReadOnly(True)
        self.stats_text.setMaximumHeight(300)
        layout.addWidget(self.stats_text)

        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        layout.addWidget(close_btn)

    def populate_stats(self):
        from consultant.input_and_macro_handlers import compute_stats

        stats = compute_stats(self.state, self.switcher)

        text = f"""📊 [Stats & Context Hygiene]
   Mode: {self.state.active_mode.upper()}
   Messages: {len(self.state.messages)} turns
   Context Used: ~{stats['total_tokens']:,} / {stats['context_window']:,} tokens ({stats['usage_pct']:.1f}%)
   Headroom Left: ~{stats['headroom']:,} tokens

📦 [Context Breakdown]
   • Loaded Code / Tool Results : ~{stats['tool_tokens']:,} tokens ({stats['tool_tokens'] / max(1, stats['total_tokens']) * 100:.1f}%)
   • Conversation History       : ~{stats['chat_tokens']:,} tokens ({stats['chat_tokens'] / max(1, stats['total_tokens']) * 100:.1f}%)
   • System Instructions        : ~{stats['system_tokens']:,} tokens ({stats['system_tokens'] / max(1, stats['total_tokens']) * 100:.1f}%)"""

        if stats['disk_cache_files']:
            text += f"\n\n💾 [KV Cache Persistence]"
            latest_cache = sorted(stats['disk_cache_files'], reverse=True)[0]
            text += f"\n   • Active Disk Cache : {latest_cache[0]} ({latest_cache[1]:.2f} MB)"
            text += f"\n   • Total Cache Space : {stats['total_disk_size_mb']:.2f} MB"

        self.stats_text.setText(text)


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

class ConsultantMainWindow(QMainWindow):
    def __init__(self, state):
        super().__init__()
        self.state = state
        self.coder_prompt = build_consultant_system_prompt()
        self.reasoner_prompt = build_diagnose_system_prompt()
        self.switcher = ModelSwitcher(state.kv_quantization_type, state.models_dir)
        self.switcher.load(state.primary_model_key)

        if state.cache_persistence_enabled:
            self.switcher.ensure_cache_dir_exists()

        self.state.messages = [{"role": "system", "content": self.coder_prompt}]
        self.worker = None

        # Track processing state for cursor feedback
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        self._is_processing = False
        self._in_prepare_mode = False
        self._new_step_pending = False

        self._workflow_prompts = []

        self.init_ui()

    def init_ui(self):
        display_name = MODEL_REGISTRY.get(self.state.primary_model_key, {}).get("display_name",
                                                                                self.state.primary_model_key)
        self.setWindowTitle(f"Coding Consultant ({display_name})")
        self.resize(1100, 800)

        # === Initialize Menu Bar ===
        self.init_menu()

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(8)

        self.web_view = QWebEngineView()
        # Enable JavaScript clipboard access
        self.web_view.settings().setAttribute(
            self.web_view.settings().WebAttribute.JavascriptCanAccessClipboard, True
        )
        self.load_chat_html()
        main_layout.addWidget(self.web_view, stretch=1)

        # === Approval Banner Widget (Initially Hidden) ===
        self.approval_widget = QWidget()
        self.approval_widget.setStyleSheet("""
            QWidget {
                background: #252526;
                border: 1px solid #cca700;
                border-radius: 6px;
                padding: 8px;
                color: #dcdcaa;
            }
            QPushButton {
                background: #333;
                color: #fff;
                border: none;
                padding: 6px 12px;
                border-radius: 4px;
                font-weight: bold;
            }
            QPushButton:hover { background: #444; }
            QPushButton#allow-btn { background: #0e639c; }
            QPushButton#allow-btn:hover { background: #1177bb; }
            QPushButton#deny-btn { background: #a1260d; }
            QPushButton#deny-btn:hover { background: #c53013; }
        """)
        approval_layout = QVBoxLayout(self.approval_widget)

        self.approval_label = QLabel()
        self.approval_label.setWordWrap(True)
        approval_layout.addWidget(self.approval_label)

        approval_btn_layout = QHBoxLayout()
        self.allow_btn = QPushButton("Allow (y)")
        self.allow_btn.setObjectName("allow-btn")
        self.allow_btn.clicked.connect(self.on_approval_allow)

        self.deny_btn = QPushButton("Deny (n)")
        self.deny_btn.setObjectName("deny-btn")
        self.deny_btn.clicked.connect(self.on_approval_deny)

        self.edit_btn = QPushButton("Edit / Feedback")
        self.edit_btn.clicked.connect(self.on_approval_edit_mode)

        approval_btn_layout.addWidget(self.allow_btn)
        approval_btn_layout.addWidget(self.deny_btn)
        approval_btn_layout.addWidget(self.edit_btn)
        approval_btn_layout.addStretch()
        approval_layout.addLayout(approval_btn_layout)

        # Feedback input row (hidden by default)
        self.feedback_container = QWidget()
        feedback_layout = QHBoxLayout(self.feedback_container)
        feedback_layout.setContentsMargins(0, 5, 0, 0)
        self.feedback_input = QLineEdit()
        self.feedback_input.setPlaceholderText("Enter feedback for denial / edit...")
        self.submit_feedback_btn = QPushButton("Submit Feedback")
        self.submit_feedback_btn.clicked.connect(self.on_approval_submit_feedback)
        feedback_layout.addWidget(self.feedback_input)
        feedback_layout.addWidget(self.submit_feedback_btn)
        self.feedback_container.hide()
        approval_layout.addWidget(self.feedback_container)

        self.approval_widget.hide()
        main_layout.addWidget(self.approval_widget)
        # ===============================================

        from PyQt6.QtWidgets import QButtonGroup, QSizePolicy

        input_area = QHBoxLayout()
        self.input_box = QTextEdit()
        self.input_box.setPlaceholderText("Type your prompt here... (Press Send or Ctrl+Enter)")
        self.input_box.setMinimumHeight(60)
        self.input_box.setMaximumHeight(120)
        self.input_box.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        button_layout = QVBoxLayout()
        button_layout.setSpacing(6)

        # === Mode Toggle Buttons Layout ===
        mode_layout = QHBoxLayout()
        mode_layout.setSpacing(6)

        self.code_mode_btn = QPushButton("💻")
        self.code_mode_btn.setToolTip("Coding mode")
        self.code_mode_btn.setCheckable(True)
        self.code_mode_btn.setChecked(True)  # Code mode default
        self.code_mode_btn.setMinimumHeight(36)  # ~10% larger
        self.code_mode_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.code_mode_btn.setStyleSheet("""
                    QPushButton {
                        background: #1e1e1e;
                        color: #555555;
                        border: 1px solid #2d2d2d;
                        border-radius: 6px;
                        font-size: 17px;
                    }
                    QPushButton:hover {
                        background: #282828;
                        color: #aaaaaa;
                        border-color: #444444;
                    }
                    QPushButton:checked {
                        background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #094771, stop:1 #0e639c);
                        color: #ffffff;
                        border: 3px solid #4ec9b0;
                        border-radius: 6px;
                    }
                """)
        self.code_mode_btn.clicked.connect(lambda: self.switch_mode("code"))

        self.think_mode_btn = QPushButton("💡")
        self.think_mode_btn.setToolTip("Thinking mode")
        self.think_mode_btn.setCheckable(True)
        self.think_mode_btn.setChecked(False)
        self.think_mode_btn.setMinimumHeight(36)  # ~10% larger
        self.think_mode_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.think_mode_btn.setStyleSheet("""
                    QPushButton {
                        background: #1e1e1e;
                        color: #555555;
                        border: 1px solid #2d2d2d;
                        border-radius: 6px;
                        font-size: 17px;
                    }
                    QPushButton:hover {
                        background: #282828;
                        color: #aaaaaa;
                        border-color: #444444;
                    }
                    QPushButton:checked {
                        background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #4a3e10, stop:1 #6e5c18);
                        color: #ffffff;
                        border: 3px solid #ffd700;
                        border-radius: 6px;
                    }
                """)
        self.think_mode_btn.clicked.connect(lambda: self.switch_mode("think"))

        # Group them to make them mutually exclusive (radio behavior)
        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)
        self.mode_group.addButton(self.code_mode_btn)
        self.mode_group.addButton(self.think_mode_btn)

        mode_layout.addWidget(self.code_mode_btn, stretch=1)
        mode_layout.addWidget(self.think_mode_btn, stretch=1)
        button_layout.addLayout(mode_layout)
        # =================================

        self.send_button = QPushButton()
        self.set_action_button_state(is_stop=False)  # Initialize as Send
        self.send_button.clicked.connect(self.handle_action)
        self.send_button.setMinimumHeight(42)
        self.send_button.setMinimumWidth(115)
        self.send_button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        button_layout.addWidget(self.send_button)

        input_area.addWidget(self.input_box, stretch=1)
        input_area.addLayout(button_layout)

        # Create status label at bottom of window
        self.token_status_label = QLabel()
        self.token_status_label.setStyleSheet("""
            QLabel {
                background: #1e1e1e;
                color: #888;
                font-style: italic;
                font-size: 13px;
                padding: 6px 12px;
                border-top: 1px solid #333;
            }
        """)
        self.token_status_label.setText("Ready")

        main_layout.addWidget(self.token_status_label)
        main_layout.addLayout(input_area)  # <--- Removed stretch=1 so it takes its natural height!

    def init_menu(self):
        """Creates the application menu bar with File operations."""
        menubar = self.menuBar()

        # File Menu
        file_menu = menubar.addMenu("&File")

        load_workflow_action = file_menu.addAction("&Load Prepared Workflow...")
        load_workflow_action.setShortcut("Ctrl+O")
        load_workflow_action.triggered.connect(self.open_prepare_file_dialog)

        save_workflow_action = file_menu.addAction("&Save Prepared Workflow...")
        save_workflow_action.setShortcut("Ctrl+S")
        save_workflow_action.triggered.connect(self.save_prepare_workflow)

        file_menu.addSeparator()

        exit_action = file_menu.addAction("E&xit")
        exit_action.setShortcut("Ctrl+Q")
        exit_action.triggered.connect(self.close)

        # Tools Menu
        tools_menu = menubar.addMenu("&Tools")

        stats_action = tools_menu.addAction("S&tatistics")
        stats_action.setShortcut("Ctrl+Shift+S")
        stats_action.triggered.connect(lambda: self.show_stats_dialog())

        help_menu = menubar.addMenu("&Help")

        about_action = help_menu.addAction("&About...")
        about_action.setShortcut("F1")
        about_action.triggered.connect(lambda: self.show_about_dialog())


    def open_prepare_file_dialog(self):
        """Opens a file picker dialog to select and run a prepared workflow file."""
        if self.worker and self.worker.isRunning():
            return

        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Prepared Workflow File",
            os.getcwd(),
            "Workflow/Text Files (*.txt *.md);;All Files (*)"
        )

        if file_path:
            self.run_prepare_workflow(file_path)

    def save_prepare_workflow(self, file_path=None):
        """Save current conversation history as a prepared workflow."""
        if self.worker and self.worker.isRunning():
            return

        # If no path provided, show save dialog
        if not file_path:
            file_path, _ = QFileDialog.getSaveFileName(
                self,
                "Save Prepared Workflow",
                os.getcwd(),
                "Workflow/Text Files (*.txt *.md);;All Files (*)"
            )

        if not file_path:
            return

        # Only check that parent directory exists (file itself doesn't need to exist)
        parent_dir = os.path.dirname(file_path)
        if parent_dir and not os.path.exists(parent_dir):
            print(f"Warning: Directory does not exist, attempting save anyway...")

        # Build workflow content from conversation history - USER PROMPTS ONLY
        workflow_lines = []

        for msg in self._workflow_prompts:
            workflow_lines.append(msg)

            # Add /send separator BEFORE each user message (except first)
            if workflow_lines:  # If there are already lines, add /send before this one
                workflow_lines.append("/send")

        workflow_text = '\n'.join(workflow_lines) + '\n'

        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(workflow_text)

            escaped_json = json.dumps(f"✅ Workflow saved to {file_path}")
            self.web_view.page().runJavaScript(f"appendSystemMessage({escaped_json});")
        except Exception as e:
            error_msg = f"Failed to save workflow: {e}"
            escaped_json = json.dumps(error_msg)
            self.web_view.page().runJavaScript(f"finalizeAssistantMessage({escaped_json});")

    def run_prepare_workflow(self, macro_file_path):
        """Shared worker initializer for both /prepare macro text and File menu dialog."""
        user_text = f"/prepare {macro_file_path}"
        escaped_json = json.dumps(user_text)
        self.web_view.page().runJavaScript(f"appendUserMessage({escaped_json});")

        # Track processing for cursor feedback & toggle button to Stop
        self._is_processing = True
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)

        self._in_prepare_mode = True
        self._new_step_pending = True  # Force first step to create a new box

        self.set_action_button_state(is_stop=True)
        self.send_button.setEnabled(True)  # Keep enabled so user can click it to stop

        self.worker = PrepareWorker(
            self.state, macro_file_path, self.coder_prompt, self.reasoner_prompt, self.switcher
        )
        self.worker.chunk_received.connect(self.on_chunk)
        self.worker.raw_response_received.connect(self.on_raw_response_received)
        self.worker.status_received.connect(self.on_status)
        self.worker.system_message_received.connect(self.on_system_message)
        self.worker.step_finished.connect(self.on_turn_finished)
        self.worker.macro_finished.connect(self.on_macro_finished)
        self.worker.error_occurred.connect(self.on_error)
        self.worker.token_footer_received.connect(self.on_token_footer)
        self.worker.start()

    def switch_mode(self, mode):
        """Switches between 'code' and 'think' modes and updates UI/models."""
        if mode not in ["think", "code"]:
            return

        # Set wait cursor during model loading (this is where the work happens)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)

        try:
            if mode == "think" and self.state.reasoning_model_key is None:
                escaped_json = json.dumps("⚠️ Reasoning model is not configured. Cannot switch to think mode.")
                self.web_view.page().runJavaScript(f"appendSystemMessage({escaped_json});")
                # Revert button state back to code
                self.code_mode_btn.setChecked(True)
                return

            self.state.active_mode = mode
            active_model = self.state.reasoning_model_key if mode == "think" else self.state.primary_model_key
            llm, context_window = self.switcher.load(active_model)

            display_name = MODEL_REGISTRY.get(active_model, {}).get("display_name", active_model)
            self.setWindowTitle(f"Coding Consultant ({display_name}) - [{mode.upper()} MODE]")

            escaped_json = json.dumps(f"Switched active mode to: {mode} ({display_name})")
            self.web_view.page().runJavaScript(f"appendSystemMessage({escaped_json});")

            footer_text = get_token_footer(self.state.messages, llm, context_window)
            self.token_status_label.setText(footer_text.strip())

            # Sync button toggle states visually
            if mode == "code":
                self.code_mode_btn.setChecked(True)
            else:
                self.think_mode_btn.setChecked(True)
        finally:
            # Always restore cursor, even on early returns or errors
            QApplication.restoreOverrideCursor()

    def handle_action(self):
        """Unified handler: acts as Stop if processing, or Send if idle."""
        if self._is_processing or (self.worker and self.worker.isRunning()):
            self.handle_stop()
        else:
            self.handle_send()

    def enterEvent(self, event):
        """Change cursor when entering the main window"""
        # Only restore default cursor if NOT processing OR if in stop mode (user clicked Stop)
        if not self._is_processing or not self.send_button.isEnabled():
            QApplication.restoreOverrideCursor()
        super().enterEvent(event)

    def leaveEvent(self, event):
        """Restore cursor when leaving the main window"""
        # Only restore default cursor if NOT processing OR in stop mode
        if not self._is_processing or not self.send_button.isEnabled():
            QApplication.restoreOverrideCursor()
        super().leaveEvent(event)

    def load_chat_html(self):
        html_content = """
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="utf-8">
            <script src="https://cdnjs.cloudflare.com/ajax/libs/marked/4.3.0/marked.min.js"></script>
            <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.8.0/styles/github-dark.min.css">
            <script src="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.8.0/highlight.min.js"></script>
            <style>
                body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #1e1e1e; color: #d4d4d4; padding: 20px; line-height: 1.6; }
                .message { margin-bottom: 20px; padding: 12px 16px; border-radius: 8px; word-break: break-word; }
                .user { background: #2d2d2d; border-left: 4px solid #0e639c; white-space: pre-wrap; }
                .assistant { background: #252526; border-left: 4px solid #4ec9b0; }
                .status-badge { color: #888; font-style: italic; font-size: 13px; margin: 10px 0; padding: 4px 8px; }
                .system-notification { background: #222; border-left: 4px solid #cca700; padding: 8px 12px; border-radius: 4px; margin-bottom: 20px; font-size: 13px; color: #dcdcaa; }

                /* Code Snippet Wrapper & Header Styling */
                .code-wrapper {
                    background: #1e1e1e;
                    border: 1px solid #333;
                    border-radius: 6px;
                    margin: 14px 0;
                    overflow: hidden;
                }
                .code-header {
                    display: flex;
                    justify-content: space-between;
                    align-items: center;
                    background: #2d2d2d;
                    padding: 6px 12px;
                    font-size: 11px;
                    color: #858585;
                    border-bottom: 1px solid #333;
                }
                .code-lang {
                    font-weight: bold;
                    letter-spacing: 0.5px;
                }
                .copy-btn {
                    background: #3c3c3c;
                    color: #cccccc;
                    border: none;
                    padding: 3px 8px;
                    border-radius: 3px;
                    cursor: pointer;
                    font-size: 11px;
                    transition: background 0.2s, color 0.2s;
                }
                .copy-btn:hover {
                    background: #0e639c;
                    color: #ffffff;
                }
                pre {
                    margin: 0 !important;
                    background: #1e1e1e !important;
                    padding: 12px !important;
                    border-radius: 0 !important;
                    border: none !important;
                    overflow-x: auto;
                }
                code { font-family: Consolas, monospace; }
                
                /* ==========================================
                   Raw Response Inspector
                   ========================================== */
                
                .raw-response-details {
                    margin-top: 14px;
                    padding-top: 8px;
                    border-top: 1px solid #3a3a3a;
                    color: #888;
                    font-size: 12px;
                }
                
                .raw-response-details summary {
                    cursor: pointer;
                    color: #858585;
                    font-weight: bold;
                    padding: 5px 0;
                    user-select: none;
                    transition: color 0.2s;
                }
                
                .raw-response-details summary:hover {
                    color: #dcdcaa;
                }
                
                .raw-response-details[open] summary {
                    color: #dcdcaa;
                    margin-bottom: 10px;
                }
                
                .raw-response-source-label {
                    color: #9da1a6;
                    font-size: 11px;
                    font-weight: bold;
                    margin: 8px 0 4px 0;
                }
                
                pre.raw-response-content {
                    white-space: pre-wrap !important;
                    overflow-wrap: anywhere;
                    word-break: break-word;
                    max-height: 500px;
                    overflow: auto;
                    background: #181818 !important;
                    border: 1px solid #3a3a3a !important;
                    border-radius: 4px !important;
                    padding: 10px !important;
                    color: #cecece;
                    font-size: 12px;
                    line-height: 1.5;
                }
            </style>
        </head>
        <body>
            <div id="chat-container"></div>
                <script>
                let currentAssistantDiv = null;
                
                // Complete stream received by the GUI.
                let currentAssistantRawText = '';
                
                // Independent snapshot received from the Python worker.
                // null means the worker snapshot has not arrived yet.
                let currentWorkerRawText = null;

                window.appendUserMessage = function(text) {
                    clearStatus();
                    const container = document.getElementById('chat-container');
                    const div = document.createElement('div');
                    div.className = 'message user';
                    div.innerText = text;
                    container.appendChild(div);
                    window.scrollTo(0, document.body.scrollHeight);
                };

                window.appendSystemMessage = function(text) {
                    clearStatus();
                    const container = document.getElementById('chat-container');
                    const div = document.createElement('div');
                    div.className = 'system-notification';
                    div.innerText = '⚙️ ' + text;
                    container.appendChild(div);
                    window.scrollTo(0, document.body.scrollHeight);
                };

                window.showStatus = function(text) {
                    const container = document.getElementById('chat-container');
                    let statusDiv = document.getElementById('active-status');
                    if (!statusDiv) {
                        statusDiv = document.createElement('div');
                        statusDiv.id = 'active-status';
                        statusDiv.className = 'status-badge';
                        container.appendChild(statusDiv);
                    }
                    statusDiv.innerText = text;
                    window.scrollTo(0, document.body.scrollHeight);
                };

                function clearStatus() {
                    const statusDiv = document.getElementById('active-status');
                    if (statusDiv) statusDiv.remove();
                }

                function startAssistantMessage(preserveWorkerRaw = false) {
                    clearStatus();
                    const container = document.getElementById('chat-container');
                    currentAssistantDiv = document.createElement('div');
                    currentAssistantDiv.className = 'message assistant';
                    // Start collecting a new streamed response.
                    currentAssistantRawText = '';
                    if (!preserveWorkerRaw) {
                        currentWorkerRawText = null;
                    }
                    container.appendChild(currentAssistantDiv);
                }

                // Called directly by Python when a new prepare step starts
                window.startNewAssistantBox = function() {
                    clearStatus();
                    const container = document.getElementById('chat-container');
                    currentAssistantDiv = document.createElement('div');
                    currentAssistantDiv.className = 'message assistant';
                    // Each prepared workflow step has independent response buffers.
                    currentAssistantRawText = '';
                    currentWorkerRawText = null;
                    container.appendChild(currentAssistantDiv);
                    window.scrollTo(0, document.body.scrollHeight);
                };

                window.appendChunk = function(text) {
                    if (!currentAssistantDiv) {
                        startAssistantMessage();
                    }
                    // Preserve the complete streamed response.
                    currentAssistantRawText += text;
                    // Existing visible streaming behavior.
                    currentAssistantDiv.innerText += text;
                };
                
                window.setWorkerRawResponse = function(text) {
                    // Store the independent Python worker snapshot.
                    currentWorkerRawText = String(text ?? '');
                };

                window.finalizeAssistantMessage = function(fullText) {
                    clearStatus();
                
                    if (!currentAssistantDiv) {
                        // Preserve the worker snapshot if no streamed message
                        // was created before finalization.
                        startAssistantMessage(true);
                    }
                
                    // ==========================================
                    // 1. Collect all available response versions
                    // ==========================================
                    const finalText = String(fullText ?? '');
                    const streamedText = currentAssistantRawText;
                    const workerText = currentWorkerRawText;
                    const rawSources = [];
                
                    // Worker-level snapshot.
                    if (workerText !== null && workerText.length > 0) {
                        rawSources.push({
                            label: 'Worker-captured stream (consultant.engine on_chunk)',
                            text: workerText
                        });
                    }
                
                    // GUI-level stream.
                    // Include separately only if it differs from worker output.
                    if (
                        streamedText &&
                        (workerText === null || streamedText !== workerText)
                    ) {                        rawSources.push({
                            label: 'GUI-captured stream',
                            text: streamedText
                        });
                    }

                    // Final assistant content stored in state.messages.
                    // Include it only if it differs from the available streams.
                    if (
                        finalText &&
                        finalText !== workerText &&
                        finalText !== streamedText
                    ) {
                        rawSources.push({
                            label: 'Final assistant content (state.messages)',
                            text: finalText
                        });
                    }
                
                    // Fallback.
                    if (rawSources.length === 0) {
                        rawSources.push({
                            label: 'Final response',
                            text: finalText
                        });
                    }
                
                    // ==========================================
                    // 2. Normal visible response rendering
                    // ==========================================
                    // Keep existing filtering behavior unchanged.
                    let cleanedText = finalText.replace(
                        /<tool_call>[\s\S]*?<\/tool_call>/g,
                        ''
                    ).trim();
                
                    if (!cleanedText) {
                        cleanedText = finalText;
                    }
                
                    let parsedHtml = '';
                
                    if (typeof marked !== 'undefined') {
                        parsedHtml = marked.parse(cleanedText);
                    } else {
                        parsedHtml =
                            '<pre><code>' +
                            cleanedText
                                .replace(/&/g, "&amp;")
                                .replace(/</g, "&lt;")
                                .replace(/>/g, "&gt;") +
                            '</code></pre>';
                    }
                
                    currentAssistantDiv.innerHTML = parsedHtml;
                
                    // ==========================================
                    // 3. Existing code block processing
                    // ==========================================
                    currentAssistantDiv.querySelectorAll('pre').forEach(pre => {
                        if (!pre.parentNode.classList.contains('code-wrapper')) {
                            const code = pre.querySelector('code');

                            let lang = 'CODE';
                            if (code) {
                                const classList = Array.from(code.classList);
                                const langClass = classList.find(
                                    c => c.startsWith('language-')
                                );
                                if (langClass) {
                                    lang = langClass
                                        .replace('language-', '')
                                        .toUpperCase();
                                }
                            }
                
                            const wrapper = document.createElement('div');
                            wrapper.className = 'code-wrapper';
                
                            const header = document.createElement('div');
                            header.className = 'code-header';
                
                            const titleSpan = document.createElement('span');
                            titleSpan.className = 'code-lang';
                            titleSpan.innerText = lang;
                
                            header.appendChild(titleSpan);
                
                            const btn = document.createElement('button');
                            btn.className = 'copy-btn';
                            btn.innerText = 'Copy';
                
                            btn.onclick = () => {
                                const textToCopy = code
                                    ? code.innerText
                                    : pre.innerText;
                
                                const textarea = document.createElement('textarea');
                
                                textarea.value = textToCopy;
                                textarea.style.position = 'fixed';
                                textarea.style.opacity = '0';
                
                                document.body.appendChild(textarea);
                
                                textarea.focus();
                                textarea.select();
                
                                try {
                                    const successful = document.execCommand('copy');
                                    btn.innerText = successful ? 'Copied!' : 'Failed';
                                } catch (err) {
                                    btn.innerText = 'Error';
                                }
                
                                document.body.removeChild(textarea);
                
                                setTimeout(() => btn.innerText = 'Copy', 2000);
                            };
                
                            header.appendChild(btn);
                            pre.parentNode.insertBefore(wrapper, pre);
                
                            wrapper.appendChild(header);
                            wrapper.appendChild(pre);
                        }
                    });
                
                
                    if (typeof hljs !== 'undefined') {
                        currentAssistantDiv.querySelectorAll('pre code').forEach(block => {
                            hljs.highlightElement(block);
                        });
                    }
                
                    // ==========================================
                    // 4. Raw Response Inspector
                    // ==========================================
                    const details = document.createElement('details');
                    details.className = 'raw-response-details';
                
                    // No "open" attribute.
                    // The inspector is therefore collapsed by default.
                
                    const summary = document.createElement('summary');
                
                    summary.textContent =
                        '🔍 Inspect raw response (hidden content, tags, tool calls, etc.)';
                
                    details.appendChild(summary);
                
                    rawSources.forEach(source => {
                        const sourceContainer = document.createElement('div');
                        sourceContainer.className = 'raw-response-source';

                        const label = document.createElement('div');
                        label.className = 'raw-response-source-label';
                        label.textContent = source.label;
                        const rawPre = document.createElement('pre');
                        rawPre.className = 'raw-response-content';
                
                        // IMPORTANT:
                        // Display raw content as literal text.
                        // Never interpret the response as HTML.
                        rawPre.textContent = source.text;

                        sourceContainer.appendChild(label);
                        sourceContainer.appendChild(rawPre);
                        details.appendChild(sourceContainer);
                    });
                
                    currentAssistantDiv.insertBefore(details, currentAssistantDiv.firstChild);
                                
                    // ==========================================
                    // 5. Reset buffers for the next response
                    // ==========================================
                    currentAssistantDiv = null;
                    currentAssistantRawText = '';
                    currentWorkerRawText = null;
                    window.scrollTo(0, document.body.scrollHeight);
                };
            </script>
        </body>
        </html>
        """
        self.web_view.setHtml(html_content, QUrl("http://localhost"))

    # === Approval Banner Handlers ===
    def show_approval_panel(self, tool_name, display_args):
        self.approval_label.setText(
            f"<b>⚠️ Consultant requests execution of:</b> <code>{tool_name}</code><br/><b>Arguments:</b> {display_args}")
        self.feedback_container.hide()
        self.feedback_input.clear()
        self.approval_widget.show()

    def on_approval_allow(self):
        self.approval_widget.hide()
        if self.worker:
            self.worker.provide_approval('y')

    def on_approval_deny(self):
        self.approval_widget.hide()
        if self.worker:
            self.worker.provide_approval('n')

    def on_approval_edit_mode(self):
        self.feedback_container.show()
        self.feedback_input.setFocus()

    def on_approval_submit_feedback(self):
        feedback = self.feedback_input.text().strip()
        self.approval_widget.hide()
        if self.worker:
            self.worker.provide_approval('edit', feedback)

    # ===============================

    def handle_send(self):
        user_text = self.input_box.toPlainText().strip()
        if not user_text or (self.worker and self.worker.isRunning()):
            return

        self._workflow_prompts.append(user_text)
        self.input_box.clear()

        # Handle quick commands first (before setting processing state)
        if user_text.startswith("/mode "):
            mode = user_text[len("/mode "):].strip()
            if mode in ["think", "code"]:
                self.switch_mode(mode)
                return
            else:
                escaped_json = json.dumps("Unknown mode. Use '/mode code' or '/mode think'.")
                self.web_view.page().runJavaScript(f"appendSystemMessage({escaped_json});")
                return

        if user_text.startswith("/prepare "):
            macro_file_path = user_text[len("/prepare "):].strip()
            self.run_prepare_workflow(macro_file_path)
            return

        if user_text == "/clear":
            self.state.messages = [{"role": "system", "content": self.coder_prompt}]
            self.web_view.page().runJavaScript("document.getElementById('chat-container').innerHTML = '';")
            escaped_json = json.dumps("Chat history cleared.")
            self.web_view.page().runJavaScript(f"appendSystemMessage({escaped_json});")
            return

        if user_text in ["/quit", "/exit"]:
            self.close()
            return

        # === Actual worker processing starts here ===
        self._is_processing = True
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        self.set_action_button_state(is_stop=True)
        self.send_button.setEnabled(True)

        escaped_json = json.dumps(user_text)
        self.web_view.page().runJavaScript(f"appendUserMessage({escaped_json});")

        self.worker = ConsultantWorker(
            self.state, user_text, self.coder_prompt, self.reasoner_prompt, self.switcher
        )

        self.worker.chunk_received.connect(self.on_chunk)
        self.worker.raw_response_received.connect(self.on_raw_response_received)
        self.worker.status_received.connect(self.on_status)
        self.worker.turn_finished.connect(self.on_turn_finished)
        self.worker.token_footer_received.connect(self.on_token_footer)
        self.worker.error_occurred.connect(self.on_error)
        self.worker.approval_requested.connect(self.show_approval_panel)
        self.worker.start()

    def handle_stop(self):
        if self.worker and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait(1000)

        # Check if we're finalizing a partial assistant message
        if self.state.messages and self.state.messages[-1]["role"] == "assistant":
            error_text = "⚠️ Response stopped by user"
            escaped_json = json.dumps(error_text)
            self.web_view.page().runJavaScript(f"finalizeAssistantMessage({escaped_json});")

        QApplication.restoreOverrideCursor()
        self.send_button.setEnabled(True)
        self.set_action_button_state(is_stop=False)
        self._is_processing = False
        self._in_prepare_mode = False

    def on_turn_finished(self, _):
        if self._is_processing and not self._in_prepare_mode:
            QApplication.restoreOverrideCursor()

        if self.state.messages and self.state.messages[-1]["role"] == "assistant":
            last_msg = self.state.messages[-1]["content"]
            escaped_json = json.dumps(last_msg)
            self.web_view.page().runJavaScript(f"finalizeAssistantMessage({escaped_json});")

        # Only reset button and finish state if this is NOT a prepare workflow step
        if not self._in_prepare_mode:
            QTimer.singleShot(10, lambda: self.send_button.setEnabled(True))
            self.send_button.setEnabled(True)
            self.set_action_button_state(is_stop=False)
            self._is_processing = False
        else:
            # Prepare mode: mark next step pending for assistant box separation
            self._new_step_pending = True

    def on_error(self, err_msg):
        # error should really trigger switch to default cursor unconditionally
        QApplication.restoreOverrideCursor()

        self.send_button.setEnabled(True)
        self.set_action_button_state(is_stop=False)
        self._is_processing = False
        self._in_prepare_mode = False  # Clear prepare mode on error

        error_text = f"⚠️ Error: {err_msg}"
        escaped_json = json.dumps(error_text)
        self.web_view.page().runJavaScript(f"finalizeAssistantMessage({escaped_json});")

    def on_macro_finished(self, msg):
        if self._is_processing:
            QApplication.restoreOverrideCursor()

        self.send_button.setEnabled(True)
        self.set_action_button_state(is_stop=False)

        self._in_prepare_mode = False
        self._is_processing = False
        self._new_step_pending = False

        escaped_json = json.dumps(msg)
        self.web_view.page().runJavaScript(f"appendSystemMessage({escaped_json});")

    def on_chunk(self, text):
        if self._in_prepare_mode and self._new_step_pending:
            self.web_view.page().runJavaScript("startNewAssistantBox();")
            self._new_step_pending = False

        escaped_json = json.dumps(text)
        self.web_view.page().runJavaScript(f"appendChunk({escaped_json});")

    def on_raw_response_received(self, raw_text):
        """Receives the complete response captured by the worker and makes it available to the Raw Response Inspector."""
        escaped_json = json.dumps(raw_text)
        self.web_view.page().runJavaScript(
            f"setWorkerRawResponse({escaped_json});"
        )

    def on_status(self, msg):
        if self._in_prepare_mode and self._new_step_pending:
            self.web_view.page().runJavaScript("startNewAssistantBox();")
            self._new_step_pending = False

        escaped_json = json.dumps(msg)
        self.web_view.page().runJavaScript(f"showStatus({escaped_json});")

    def on_system_message(self, msg):
        escaped_json = json.dumps(msg)
        self.web_view.page().runJavaScript(f"appendSystemMessage({escaped_json});")

    def on_token_footer(self, footer_text):
        # Update the status label at bottom of window
        self.token_status_label.setText(footer_text.strip())

    def set_action_button_state(self, is_stop: bool):
        """Centralized helper to update the Send/Stop button text, style, and width."""
        if is_stop:
            self.send_button.setText("⏹️ Stop")
            self.send_button.setStyleSheet("""
                QPushButton {
                    background: #a1260d;
                    color: #ffffff;
                    border: 1px solid #c53013;
                    border-radius: 6px;
                    font-size: 14px;
                    font-weight: bold;
                    padding: 10px 25px;
                }
                QPushButton:hover {
                    background: #c53013;
                }
            """)
        else:
            self.send_button.setText("✈️ Send")
            self.send_button.setStyleSheet("""
                QPushButton {
                    background: #252526;
                    color: #ffffff;
                    border: 1px solid #333333;
                    border-radius: 6px;
                    font-size: 14px;
                    font-weight: bold;
                    padding: 10px 25px;
                }
                QPushButton:hover {
                    background: #2d2d2d;
                    border-color: #0e639c;
                }
            """)

    def show_stats_dialog(self):
        """Opens a modal window displaying statistics and context hygiene info."""
        dialog = StatsDialog(self.state, self.switcher)
        dialog.populate_stats()
        dialog.exec()

    def show_about_dialog(self):
        dialog = AboutDialog()
        dialog.exec()
