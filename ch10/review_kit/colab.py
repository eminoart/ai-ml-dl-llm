"""코랩에서만 되는 일: 보안 비밀, 드라이브"""
import sys
from pathlib import Path

from .config import DRIVE_FOLDER, KEY_NAME, OLD_KEY_NAME

DRIVE_ROOT = Path("/content/drive")


def in_colab():
    """코랩 런타임이면 True"""
    return "google.colab" in sys.modules


def get_secret(name):
    """코랩 보안 비밀 값을 읽는다. 못 읽으면 이유를 출력하고 None"""
    if not in_colab():
        return None
    from google.colab import userdata

    try:
        return userdata.get(name)
    except userdata.SecretNotFoundError:
        print(f"보안 비밀 {name} 없음: 이름 확인")
        if name == KEY_NAME:
            print(f"  {OLD_KEY_NAME}로 만들었다면 이름을 {name}로 바꾸기")
    except userdata.NotebookAccessError:
        print(f"보안 비밀 {name}: 노트북 액세스가 꺼져 있음")
    except userdata.TimeoutException:
        print("보안 비밀은 코랩 화면에서 실행할 때만 읽힘")
    return None


def mount_drive():
    """코랩이면 드라이브를 연결한다. 연결되면 True, 아니면 False

    거부하거나 코랩 밖이면 False(캐시는 세션 디스크·현재 폴더에 둔다)
    """
    if not in_colab():
        return False
    from google.colab import drive

    try:
        drive.mount(str(DRIVE_ROOT))
    except Exception as error:  # noqa: BLE001 거부·시간 초과 등
        print("드라이브 연결 안 됨:", error)
        return False
    return (DRIVE_ROOT / "MyDrive").exists()


def result_dir(chapter):
    """결과 저장 폴더. 코랩이면 드라이브, 아니면 현재 폴더 아래"""
    if in_colab():
        if not (DRIVE_ROOT / "MyDrive").exists():
            raise RuntimeError(
                "드라이브가 연결되지 않음: 드라이브 연결 셀부터 실행"
            )
        base = DRIVE_ROOT / "MyDrive" / DRIVE_FOLDER
    else:
        base = Path.cwd() / "_local_drive" / DRIVE_FOLDER
    folder = base / chapter
    folder.mkdir(parents=True, exist_ok=True)
    return folder
