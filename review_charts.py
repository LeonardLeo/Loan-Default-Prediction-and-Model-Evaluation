from pathlib import Path
from PIL import Image
from io import BytesIO
import base64
for path in sorted(Path("results").glob("*.png")):
    with Image.open(path) as img:
        img.thumbnail((1000,700))
        buf=BytesIO();img.convert("RGB").save(buf,format="JPEG",quality=85)
    s=base64.b64encode(buf.getvalue()).decode()
    for i in range(0,len(s),6000):
        print(f"CHART_{path.stem}_{i//6000} "+s[i:i+6000])
