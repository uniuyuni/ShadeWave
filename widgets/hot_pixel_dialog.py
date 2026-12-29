"""
ホットピクセルの表を作るダイアログ。Filter ボタン横の「Hot Px」から開く。
表作りは裏のスレッドで行い、閉じても続く (開き直すと進み具合が出る)。MainWidget が 1 個だけ持つ。
"""
import threading

from kivy.clock import Clock as KVClock
from kivy.properties import BooleanProperty as KVBooleanProperty, StringProperty as KVStringProperty
from kivy.uix.modalview import ModalView as KVModalView

import macos as device
import utils.dialogutils as dialogutils
from cores import hot_pixel_table


class HotPixelDialog(KVModalView):
    status = KVStringProperty("")
    running = KVBooleanProperty(False)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._cancel = threading.Event()

    def on_kv_post(self, base_widget):
        dialogutils.install_ref_scaling(self)

    def on_pre_open(self):
        if not self.running:
            self.status = hot_pixel_table.summary()

    def choose_folder(self):
        self._choose("folder", "dir", "Select a folder of RAW photos")

    def choose_dark_frame(self):
        self._choose("dark", "open", "Select a lens-cap RAW frame")

    def cancel(self):
        self._cancel.set()

    def _choose(self, action, mode, title):
        def selected(selection):
            if selection:
                path = selection[0]
                self._start(action, path.decode() if isinstance(path, bytes) else path)
        device.FileChooser(title=title, mode=mode, on_selection=selected).run()

    def _start(self, action, path):
        if self.running:
            return
        self.running = True
        self._cancel.clear()
        self.status = "Reading..."

        def post(**values):
            KVClock.schedule_once(lambda _dt: [setattr(self, k, v) for k, v in values.items()], 0)

        def job():
            message = hot_pixel_table.run_action(
                action, path, cancel=self._cancel.is_set,
                progress=lambda done, total, file: post(status=f"{done}/{total}  {file.name}"))
            post(status=message, running=False)

        threading.Thread(target=job, daemon=True).start()
