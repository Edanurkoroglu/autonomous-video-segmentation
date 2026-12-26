import pandas as pd
import os

def parse_multiline(text):
    """
    CSV'deki '1. 23.0s - 40.0s | eylem' şeklindeki satır atlamalı metni,
    Aşama numarasına (1, 2, 3...) göre ayıklayıp bir sözlüğe (dict) çevirir.
    """
    if pd.isna(text) or str(text).strip() == "" or "Bulunamadı" in str(text) or "Başarısız" in str(text):
        return {}
    
    parsed = {}
    lines = str(text).strip().split('\n')
    for line in lines:
        line = line.strip()
        if not line: continue
        
        # Noktadan öncesini 'Aşama Numarası', sonrasını 'Değer' olarak ayır
        parts = line.split('.', 1)
        if len(parts) == 2 and parts[0].isdigit():
            stage = int(parts[0])
            val = parts[1].strip()
            parsed[stage] = val
    return parsed

def process_csv(input_csv):
    print(f"[+] Veriler okunuyor: {input_csv}")
    
    # Eski (virgüllü) başlık kalmışsa otomatik onar
    try:
        with open(input_csv, 'r', encoding='utf-8-sig') as f:
            lines = f.readlines()
        if lines and 'Video_Name,Prompt_Stratejisi' in lines[0]:
            lines[0] = lines[0].replace(',', ';')
            with open(input_csv, 'w', encoding='utf-8-sig') as f:
                f.writelines(lines)
    except:
        pass

    # Eskiden virgüldü, v2 ile artık noktalı virgül (;) kullanıyoruz.
    df = pd.read_csv(input_csv, sep=';', encoding='utf-8-sig')
    
    # Aynı videoları grupla
    grouped = df.groupby('Video_Name')
    
    for vid, group in grouped:
        rows = []
        
        # Stratejilerin satırlarını filtrele
        zs_row = group[group['Prompt_Stratejisi'] == 'Zero-Shot']
        fs_row = group[group['Prompt_Stratejisi'] == 'Few-Shot']
        cot_row = group[group['Prompt_Stratejisi'] == 'Temporal CoT']
        
        # Gerçek değerler (GT) her üçünde de aynıdır, ilk bulduğumuzdan çekiyoruz
        gt_dict = {}
        if not group.empty:
            gt_dict = parse_multiline(group.iloc[0]['Gercek_Degerler_GT'])
            
        # AI Tahminlerini ayıkla
        zs_dict = parse_multiline(zs_row.iloc[0]['AI_Tahminleri']) if not zs_row.empty else {}
        fs_dict = parse_multiline(fs_row.iloc[0]['AI_Tahminleri']) if not fs_row.empty else {}
        cot_dict = parse_multiline(cot_row.iloc[0]['AI_Tahminleri']) if not cot_row.empty else {}
        
        # 1'den 9'a kadar (Makro-Aşamalar) satırları oluştur
        for stage in range(1, 10):
            rows.append({
                'Aşama (Stage)': stage,
                'Gerçek Değerler (GT)': gt_dict.get(stage, '-'),
                'Zero-Shot Tahmini': zs_dict.get(stage, '-'),
                'Few-Shot Tahmini': fs_dict.get(stage, '-'),
                'Temporal CoT Tahmini': cot_dict.get(stage, '-')
            })
            
        # Temiz ve yan yana (Pivot) tabloyu oluştur
        out_df = pd.DataFrame(rows)
        
        # Video ismine uygun dosya adı yarat
        base_name = vid.replace('.mp4', '')
        out_name = os.path.join(os.path.dirname(input_csv), f"Karsilastirma_{base_name}.csv")
        
        # Türkçe Excel için noktalı virgül (sep=';') ve utf-8-sig ile kaydet
        out_df.to_csv(out_name, index=False, sep=';', encoding='utf-8-sig')
        print(f"  -> Başarıyla oluşturuldu: Karsilastirma_{base_name}.csv")

if __name__ == "__main__":
    csv_path = "./resultsv2/AVS_Gemini_Results_v2.csv"
    if os.path.exists(csv_path):
        process_csv(csv_path)
        print("\nTüm dönüştürme işlemleri başarıyla tamamlandı! resultv2 klasörüne bakabilirsiniz.")
    else:
        print(f"HATA: '{csv_path}' dosyası bulunamadı! AVS V2 ajanı çalışıyor mu?")
