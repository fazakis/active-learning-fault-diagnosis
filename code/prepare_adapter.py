"""Generate the study's no-replacement adapter from the installed BSD dependency."""
from pathlib import Path
from tempfile import TemporaryDirectory
import inspect
import subprocess
from skactiveml.pool import TypiClust

folder = Path(__file__).resolve().parent
with TemporaryDirectory() as scratch:
    upstream = Path(scratch) / 'upstream.py'
    upstream.write_text(inspect.getsource(TypiClust))
    subprocess.run(['patch', '--silent', str(upstream), str(folder / 'typiclust.patch')], check=True)
    module = inspect.getmodule(TypiClust)
    source = inspect.getsource(module).replace(inspect.getsource(TypiClust), upstream.read_text())
    source = source.replace('from ..', 'from skactiveml.')
    (folder / 'typi_clust_fixed.py').write_text(source)
