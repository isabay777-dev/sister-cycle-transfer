"""Local offsets in the archived annotation file. No network operation."""
from pathlib import Path
total=966899095
chunk=8_000_000
def name(a):
    return Path('ranges')/f'bozek_{a:09d}.jsonpart'
