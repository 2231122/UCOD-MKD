"""Optional local paths; command-line arguments override these defaults."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
try:
    import local_paths
except ImportError:
    local_paths = None

BACKBONE_PATH = Path(getattr(local_paths, 'PVT_BACKBONE_PATH', None) or ROOT / 'checkpoints/pvt_v2_b4.pth')
TEST_ROOT = Path(getattr(local_paths, 'TEST_DATA_ROOT', None) or ROOT / 'data/Test')
