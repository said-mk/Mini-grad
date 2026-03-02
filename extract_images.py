import json
import base64
import os

with open('demo.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

img_count = 0
for cell in nb.get('cells', []):
    if cell.get('cell_type') == 'code':
        for output in cell.get('outputs', []):
            if 'data' in output and 'image/png' in output['data']:
                img_data = output['data']['image/png']
                img_bytes = base64.b64decode(img_data)
                
                output_path = f'output_image_{img_count}.png'
                with open(output_path, 'wb') as img_f:
                    img_f.write(img_bytes)
                print(f"Saved {output_path}")
                img_count += 1
