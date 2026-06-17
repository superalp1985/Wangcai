"""
异步翻译工作线程
严格按照 plan.txt 3.8 节代码框架实现
"""
from qt_compat import QThread, Signal
import time


class AsyncTranslationWorker(QThread):
    """
    异步翻译工作线程
    信号：
    - token_received(str): 收到一个新 token
    - sentence_finished(str, str): 句子翻译完成（src, full_tgt）
    - error_occurred(str): 发生错误

    参考：plan.txt 3.8 节 核心代码（第279-301行）
    """
    token_received = Signal(str)
    sentence_finished = Signal(str, str)  # src, full_tgt
    error_occurred = Signal(str)

    def __init__(self, translator):
        super().__init__()
        self.translator = translator
        self.text = ""
        self.context = []   # 上下文历史
        self.name_list = []  # 参会人员名单
        self.glossary_lines = []
        self.target_lang = "en"
        self._cancelled = False

    def prepare(self, text, context, name_list=None, target_lang="en", glossary_lines=None):
        """准备翻译任务"""
        self.text = text
        self.context = context
        self.name_list = name_list or []
        self.glossary_lines = glossary_lines or []
        self.target_lang = target_lang
        self._cancelled = False

    def run(self):
        """执行翻译（在线程中）"""
        full = ""
        try:
            try:
                stream = self.translator.translate_stream(
                    self.text,
                    self.context,
                    target_lang=self.target_lang,
                    glossary_lines=self.glossary_lines,
                )
            except TypeError:
                stream = self.translator.translate_stream(self.text, self.context, self.name_list)
            for token in stream:
                if self._cancelled:
                    break
                full += token
                self.token_received.emit(token)
            if not self._cancelled:
                self.sentence_finished.emit(self.text, full)
        except Exception as e:
            self.error_occurred.emit(str(e))

    def cancel(self):
        """取消翻译"""
        self._cancelled = True


# ============================================================
# 探测脚本：验证异步翻译工作线程
# ============================================================

if __name__ == '__main__':
    print("=== AsyncTranslationWorker 探测 ===\n")

    # 需要 translator 实例（简化：用 mock）
    class MockTranslator:
        def translate_stream(self, text, context, name_list):
            # 模拟流式返回
            result = f"[翻译]{text}[/翻译]"
            for ch in result:
                yield ch
                import time
                time.sleep(0.05)  # 模拟延迟

    translator = MockTranslator()
    worker = AsyncTranslationWorker(translator)

    # 连接信号
    tokens = []
    def on_token(t):
        tokens.append(t)
        print(f"  token: '{t}'", end='', flush=True)
    def on_finished(src, tgt):
        print(f"\n  finished: src='{src}', tgt='{tgt}'")
    def on_error(err):
        print(f"\n  error: {err}")

    worker.token_received.connect(on_token)
    worker.sentence_finished.connect(on_finished)
    worker.error_occurred.connect(on_error)

    # 开始翻译
    print("[探测] 开始翻译 '你好世界'...")
    worker.prepare("你好世界", [], [])
    worker.start()

    # 等待完成
    worker.wait()
    print(f"\n[探测] 全部 token: '{''.join(tokens)}'")
    print("[探测] 完成")
