import json

from django.core.management.base import BaseCommand, CommandError

from website import speech_diagnostics
from website.views import get_speech


class Command(BaseCommand):
    help = '檢查目前網站 Python 的 Azure 設定；只有 --synthesize 才實際呼叫 Azure。'

    def add_arguments(self, parser):
        parser.add_argument('--require-azure', action='store_true', help='Azure未就緒時回傳非零狀態。')
        parser.add_argument('--synthesize', action='store_true', help='實際合成一次並驗證WAV、字幕與嘴型，會使用Azure額度。')
        parser.add_argument('--text', default='你好，我是資科萬事通。這是一段語音與嘴型同步測試。')

    def handle(self, *args, **options):
        try:
            service = get_speech()
            result = speech_diagnostics.status(service)
        except Exception:
            raise CommandError('無法檢查語音設定；請確認原語音檔案、讀取權限與目前Python環境。') from None
        result['python_executable'] = speech_diagnostics.runtime_python()
        if options['synthesize']:
            if not result['configured']:
                raise CommandError('Azure尚未就緒，未送出合成請求；請先修正套件或語音設定。')
            try:
                payload = service.speak([options['text']])
            except service.SpeechError as exc:
                raise CommandError(str(exc)) from None
            except Exception:
                raise CommandError('Azure合成驗證失敗；未輸出金鑰、音訊或SDK原始錯誤。') from None
            try:
                result.update(speech_diagnostics.verify_synthesis(payload, result['voice'], 1))
            except ValueError as exc:
                raise CommandError(str(exc)) from None
        self.stdout.write(json.dumps(result, ensure_ascii=False, indent=2))
        if not result['configured']:
            self.stderr.write('注意：Azure未就緒；自動語音可能改用瀏覽器備援或只顯示字幕。')
            if options['require_azure']:
                raise CommandError('Azure尚未就緒。')
