import json

def extract_code(ipynb_path, output_path):
    with open(ipynb_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    with open(output_path, 'w', encoding='utf-8') as out:
        for cell in data['cells']:
            if cell['cell_type'] == 'code':
                source = cell['source']
                out.write("# %% Code Cell\n")
                if isinstance(source, list):
                    out.writelines(source)
                else:
                    out.write(source)
                out.write("\n\n")

if __name__ == "__main__":
    print("Starting extraction...")
    extract_code(r"d:\Practice\ml-projects\Vishwanath.ipynb", r"d:\Practice\ml-projects\original_logic.py")
    print("Done extraction")
