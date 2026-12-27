from contextlib import nullcontext
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from league_knowledge_platform import defaults
from scripts import acquire_corpus


class AcquireCorpusTests(unittest.TestCase):
    def test_start_and_resume_share_the_same_databases_and_bronze(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            with (
                patch.object(defaults, "PROJECT_ROOT", root),
                patch.object(acquire_corpus.core, "YouTubeCaptionProvider", nullcontext),
                patch.object(acquire_corpus.core.TranscriptAPICaptionProvider, "from_environment", return_value=None),
                patch.object(acquire_corpus.core, "DeepSeekSelectionAdapter", nullcontext),
                patch.object(acquire_corpus.core, "YouTubeDiscovery", return_value=object()),
                patch.object(acquire_corpus.core, "AcquisitionRunService") as service,
                patch("builtins.print"),
            ):
                with patch.object(sys, "argv", ["acquire_corpus"]):
                    acquire_corpus.main()
                with patch.object(sys, "argv", ["acquire_corpus", "--resume", "existing-run"]):
                    acquire_corpus.main()
            service.return_value.start_new_run.assert_called_once_with()
            service.return_value.resume_run.assert_called_once_with("existing-run")
            for call in service.call_args_list:
                self.assertEqual(call.args[0].path, root / defaults.ACQUISITION_RUN_PATH)
                self.assertEqual(call.kwargs["catalog_reader"].path, root / defaults.SOURCE_CATALOG_PATH)
                self.assertEqual(call.kwargs["bronze_config"].root, root / defaults.BRONZE_ROOT)
            self.assertFalse((root / defaults.GOLD_ROOT).exists())
            self.assertFalse((root / defaults.RETRIEVAL_INDEX_PATH).exists())
