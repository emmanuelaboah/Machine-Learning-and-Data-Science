"""Optional local export of the prepared audiobook splits."""

from ml_studies.audiobooks import export, prepare

__all__ = ["prepare"]

if __name__ == "__main__":
    export()
