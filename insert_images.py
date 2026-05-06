import docx
from docx.shared import Inches
import re

mapping = {
    'Hình 4.1': 'reports/figures/eda/01_class_distribution.png',
    'Hình 4.2': 'reports/figures/eda/02_correlation_with_target.png',
    'Hình 4.3': 'reports/figures/eda/03_correlation_heatmap.png',
    'Hình 4.4': 'reports/figures/eda/05_boxplots_by_class.png',
    'Hình 5.2': 'reports/figures/clustering/03_pca_clusters.png',
    'Hình 6.1': 'reports/figures/models/01_roc_curves.png',
    'Hình 6.2': 'reports/figures/shap/02_shap_summary_beeswarm.png',
    'Hình 6.3': 'reports/figures/shap/05_shap_waterfall.png',
    'Hình 7.1': 'reports/figures/01_architecture_7_1.png',
    'Hình 7.2': 'reports/figures/02_frontend_ui_7_2.png',
    'Hình 7.3': 'reports/figures/03_swagger_ui_7_3.png'
}

doc = docx.Document('Báo cáo BTL khai phá dữ liệu (1).docx')

for p in doc.paragraphs:
    text = p.text.strip()
    # Skip empty lines
    if not text:
        continue
        
    for prefix, img_path in mapping.items():
        if text.startswith(prefix):
            # Check if this is in TOC (TOC lines usually end with a page number, so the last character is a digit)
            # Actually, sometimes there is a tab or space before the digit.
            # We can check if it ends with a digit. 
            # Note: "Hình 7.1: Sơ đồ luồng dữ liệu (Data Flow) từ Frontend đến Backend API" does NOT end with digit.
            # "Hình 5.2: Trực quan hóa phân cụm bằng phương pháp giảm chiều PCA 2D" ends with "D".
            if re.search(r'\d+$', text):
                # It's in the TOC
                print(f"Skipping TOC entry: {text}")
                continue
                
            print(f"Found {prefix} in body, inserting image...")
            new_p = p.insert_paragraph_before()
            run = new_p.add_run()
            try:
                run.add_picture(img_path, width=Inches(5.5))
                new_p.alignment = 1 # Center align the image
                p.alignment = 1 # Center align the caption
            except Exception as e:
                print(f"Error inserting {img_path}: {e}")

doc.save('Báo cáo BTL hoàn chỉnh.docx')
print("Done!")
