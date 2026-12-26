from PyQt6.QtWidgets import QVBoxLayout, QTextEdit, QPushButton, QDialog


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
