import os
import json
import time
import re
import requests
import pandas as pd
from datetime import datetime
from dotenv import load_dotenv
from tqdm import tqdm
from rich.console import Console
from rich.panel import Panel
from google import genai
import dashscope
from dashscope import MultiModalConversation

console = Console()

def print_header():
    console.print(Panel.fit("[bold cyan]Otonom Endüstriyel Video Segmentasyon Hattı (V2)[/bold cyan]\nDurum: [bold green]Aktif[/bold green] | Ortam: [bold yellow]Yerel CLI[/bold yellow]", border_style="cyan"))

print_header()

# 1. Ortam Değişkenlerini Yükle
load_dotenv()
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
DASHSCOPE_API_KEY = os.environ.get("DASHSCOPE_API_KEY")
MAX_RUN_LIMIT = int(os.environ.get("MAX_RUN_LIMIT", 62))

if not GEMINI_API_KEY or not DASHSCOPE_API_KEY or "buraya" in GEMINI_API_KEY:
    console.print("[bold red]HATA:[/bold red] Lütfen .env dosyasındaki API şifrelerini doldurun!")
    exit(1)

gemini_client = genai.Client(api_key=GEMINI_API_KEY)
dashscope.api_key = DASHSCOPE_API_KEY
console.print("[green]API İstemcileri Başarıyla Başlatıldı.[/green]")

# 2. Klasör Ayarları (V2)
RESULTS_DIR = "./resultsv2"
STATE_DIR = "./state"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(STATE_DIR, exist_ok=True)

state_file = os.path.join(STATE_DIR, "AVS_analiz_durumu_v2.json")
gemini_csv = os.path.join(RESULTS_DIR, "AVS_Gemini_Results_v2.csv")
qwen_csv = os.path.join(RESULTS_DIR, "AVS_Qwen_Results_v2.csv")

# 3. Yardımcı Fonksiyonlar
def extract_json(text):
    if not text: return []
    try:
        match = re.search(r'\[.*\]', text.replace('\n', ''), re.DOTALL)
        if match:
            return json.loads(match.group(0))
        else:
            return []
    except json.JSONDecodeError:
        try:
            return json.loads(text)
        except:
            return []

def calculate_miou(pred_data, gt_data):
    if not gt_data or not pred_data: return 0.0
    iou_scores = []
    for pred in pred_data:
        p_start = float(pred.get('baslangic_saniye', 0))
        p_end = float(pred.get('bitis_saniye', 0))
        if p_end <= p_start: continue
        
        max_iou = 0
        for gt in gt_data:
            gt_start = float(gt.get('start_time', 0))
            gt_end = float(gt.get('end_time', 0))
            if gt_end <= gt_start: continue
            
            intersection = max(0, min(p_end, gt_end) - max(p_start, gt_start))
            union = (p_end - p_start) + (gt_end - gt_start) - intersection
            iou = intersection / union if union > 0 else 0
            if iou > max_iou: max_iou = iou
        iou_scores.append(max_iou)
    return sum(iou_scores) / len(iou_scores) if iou_scores else 0.0

def save_to_csv(filepath, data):
    df = pd.DataFrame([data])
    if not os.path.isfile(filepath):
        df.to_csv(filepath, sep=';', index=False, encoding='utf-8-sig')
    else:
        df.to_csv(filepath, sep=';', mode='a', header=False, index=False, encoding='utf-8-sig')

def download_file(filename):
    if os.path.exists(filename): return
    dl_url = f"https://zenodo.org/records/4047982/files/{filename}?download=1"
    response = requests.get(dl_url, stream=True)
    total_size_in_bytes = int(response.headers.get('content-length', 0))
    block_size = 1024 * 8
    
    with open(filename, 'wb') as file, tqdm(
            desc=filename,
            total=total_size_in_bytes,
            unit='iB',
            unit_scale=True,
            unit_divisor=1024,
        ) as bar:
        for data in response.iter_content(block_size):
            file.write(data)
            bar.update(len(data))

# V2: Yeni Formatlayıcı Fonksiyonlar
def format_gt_data(gt_data):
    if not gt_data: return "Etiket Bulunamadı"
    lines = []
    for i, item in enumerate(gt_data):
        st = item.get('start_time', 0)
        et = item.get('end_time', 0)
        act = item.get('action_id', 'Bilinmiyor')
        lines.append(f"{i+1}. {st}s - {et}s | {act}")
    return "\n".join(lines)

def format_pred_data(pred_data):
    if not pred_data: return "Analiz Başarısız (Yok)"
    lines = []
    for i, item in enumerate(pred_data):
        st = item.get('baslangic_saniye', 0)
        et = item.get('bitis_saniye', 0)
        act = item.get('eylem_adi', 'Bilinmiyor')
        conf = item.get('guven_skoru', '0.0')
        lines.append(f"{i+1}. {st}s - {et}s | {act} (Güven: {conf})")
    return "\n".join(lines)


# 4. Promptlar
prompts = {
    "Zero-Shot": """Sen uzman bir Endüstri Mühendisisin. Bu videodaki ahşap kutu montaj sürecini analiz et.
DİKKAT KURALI: Videoyu mikroskobik 2-3 saniyelik hareketlere (el kaldırma, uzanma vb.) BÖLME! 
Montaj süreci toplam 9 ana aşamadan (macro-action) oluşmaktadır ve her aşama yaklaşık 15-40 saniye sürer. 
Lütfen videodaki bu uzun, bütünsel ana aşamaları bul ve sadece JSON formatında listele. Başka metin yazma.
Örnek Format:
[
  {"baslangic_saniye": 23.0, "bitis_saniye": 40.5, "eylem_adi": "taban_parcasini_yerlestirme", "guven_skoru": 0.95}
]""",
    "Few-Shot": """Sen uzman bir Endüstri Mühendisisin. Ahşap kutu montajını analiz et.
Montaj süreci 15-40 saniye süren şu 9 Ana Aşamadan (Makro-Therblig) oluşmaktadır:
1. Taban ve yan panellerin hizalanması
2. Panellerin birbirine geçirilmesi
3. Vidaların veya matkabın hazırlanması
4. Birinci köşenin vidalanması
...gibi bütünsel aşamalar.
KURAL: Kısa ve ufak hareketleri kesinlikle yazma! Bana sadece bu uzun süreli 9 büyük ana aşamanın (1. aşama, 2. aşama vb.) başlangıç ve bitiş saniyelerini bul.
Sadece JSON çıktısı ver:
[
  {"baslangic_saniye": 23.0, "bitis_saniye": 40.0, "eylem_adi": "yan_panelleri_hizalama", "guven_skoru": 0.95}
]""",
    "Temporal CoT": """Sen uzman bir Endüstri Mühendisisin. Ahşap kutu montajını adım adım düşünerek analiz et.
GÖREVİN: Videoyu saniyelik mikro hareketlere bölmek DEĞİLDİR. Senin görevin, ortalama 15-40 saniye süren 9 BÜYÜK montaj aşamasını (makro hareket) sırayla bulmaktır.
Adım 1: Videonun başındaki boş bekleyişleri atla. Montajın başladığı ilk büyük blok hangi saniyeler arasında? (Örn: 23-40)
Adım 2: Birinci blok bittikten sonra başlayan ikinci büyük montaj bloku hangi saniyeler arasında? (Örn: 44-57)
Lütfen bu zinciri takip ederek 9 ana bloku bul. Ancak EKRANA SADECE son JSON çıktısını ver, düşünce sürecini içinden yap.
[
  {"baslangic_saniye": 23.1, "bitis_saniye": 40.2, "eylem_adi": "birinci_blok_montaj", "guven_skoru": 0.98}
]"""
}

# 5. Otonom Döngü
console.print("[yellow]Zenodo arşivi taranıyor...[/yellow]")
url = "https://zenodo.org/records/4047982"
html = requests.get(url).text
video_files = sorted(list(set(re.findall(r'files/([a-zA-Z0-9_]+\.mp4)', html))))
csv_files = sorted(list(set(re.findall(r'files/([a-zA-Z0-9_]+\.csv)', html))))
console.print(f"[bold green]Toplam {len(video_files)} video ve {len(csv_files)} etiket dosyası bulundu.[/bold green]")

islenen_video_sayisi = 0

while True:
    if islenen_video_sayisi >= MAX_RUN_LIMIT:
        console.print(f"\n[bold magenta]🎉 Belirlenen çalışma limiti ({MAX_RUN_LIMIT} video) tamamlandı! Sistem durdu.[/bold magenta]")
        break

    # State oku
    analiz_durumu = {}
    if os.path.exists(state_file):
        try:
            with open(state_file, "r") as f:
                analiz_durumu = json.load(f)
        except:
            analiz_durumu = {}

    siradaki_video = None
    for v in video_files:
        if v not in analiz_durumu:
            siradaki_video = v
            break

    if not siradaki_video:
        console.print("\n[bold magenta]🎉 TÜM VİDEOLARIN ANALİZİ TAMAMLANDI![/bold magenta]")
        break

    console.rule(f"[bold cyan]SIRADAKİ VİDEO: {siradaki_video}[/bold cyan]")
    
    base_prefix = siradaki_video.split("_cam")[0]
    csv_name = base_prefix + ".csv"
    
    download_file(siradaki_video)
    
    # Zenodo Rate Limit / Bozuk İndirme Koruması
    if os.path.exists(siradaki_video) and os.path.getsize(siradaki_video) < 1024 * 1024: # 1 MB altıysa bozuk HTML inmiştir
        console.print(f"[bold red]HATA: İndirilen {siradaki_video} bozuk/küçük. Zenodo indirme limitine takıldınız. 60sn bekleniyor...[/bold red]")
        os.remove(siradaki_video)
        time.sleep(60)
        continue

    if csv_name in csv_files:
        download_file(csv_name)
    
    gt_data = []
    if os.path.exists(csv_name):
        gt_data = pd.read_csv(csv_name, header=None, names=["action_id", "start_time", "end_time"]).to_dict('records')
    else:
        console.print(f"[yellow]Uyarı: {csv_name} bulunamadı, IoU 0.0 olacak.[/yellow]")

    console.print("[cyan]Gemini'ye video yükleniyor (Processing)...[/cyan]")
    gemini_video = gemini_client.files.upload(file=siradaki_video)
    while gemini_video.state.name == "PROCESSING":
        time.sleep(5)
        gemini_video = gemini_client.files.get(name=gemini_video.name)

    for prompt_name, prompt_text in prompts.items():
        console.print(f"\n[bold]--- Strateji: {prompt_name} ---[/bold]")
        
        # Gemini
        console.print("Gemini-2.5-Flash analiz ediyor...")
        gemini_json = []
        for attempt in range(3):
            try:
                gemini_resp = gemini_client.models.generate_content(
                    model='gemini-2.5-flash',
                    contents=[gemini_video, prompt_text]
                )
                gemini_json = extract_json(gemini_resp.text)
                break
            except Exception as e:
                console.print(f"[red]Gemini Hatası ({attempt+1}/3): {e}[/red]")
                if "RESOURCE_EXHAUSTED" in str(e) or "429" in str(e):
                    if attempt < 2:
                        console.print("[yellow]Rate Limit aşıldı. 60 saniye bekleniyor...[/yellow]")
                        time.sleep(60)
                else: break
                
        gemini_miou = calculate_miou(gemini_json, gt_data)
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # YENİ V2 SATIR FORMATI
        gemini_row = {
            "Video_Name": siradaki_video,
            "Prompt_Stratejisi": prompt_name,
            "mIoU_Skoru": round(gemini_miou, 4),
            "Gercek_Degerler_GT": format_gt_data(gt_data),
            "AI_Tahminleri": format_pred_data(gemini_json),
            "Tahmin_Sayisi": len(gemini_json),
            "Tarih": timestamp
        }
        save_to_csv(gemini_csv, gemini_row)
        console.print(f"[green]>> Gemini {prompt_name} sonucu V2 CSV'ye kaydedildi (mIoU: {gemini_miou:.2f})[/green]")
                
        # Qwen
        console.print("Qwen-VL-Max analiz ediyor...")
        qwen_json = []
        for attempt in range(3):
            try:
                qwen_messages = [{
                    "role": "user",
                    "content": [
                        {"video": f"file://{os.path.abspath(siradaki_video)}"},
                        {"text": prompt_text}
                    ]
                }]
                qwen_resp = MultiModalConversation.call(
                    model="qwen-vl-max",
                    messages=qwen_messages
                )
                
                if qwen_resp.status_code != 200:
                    raise Exception(f"DashScope API: {qwen_resp.code} - {qwen_resp.message}")
                    
                qwen_json = extract_json(qwen_resp.output.choices[0].message.content)
                break
            except Exception as e:
                console.print(f"[red]Qwen Hatası ({attempt+1}/3): {e}[/red]")
                if "Throttling" in str(e) or "rate limit" in str(e).lower() or "429" in str(e) or "InvalidApiKey" in str(e):
                    if attempt < 2:
                        console.print("[yellow]Rate Limit / Api Hatası. 60 saniye bekleniyor...[/yellow]")
                        time.sleep(60)
                else: break

        qwen_miou = calculate_miou(qwen_json, gt_data)
        
        # YENİ V2 SATIR FORMATI
        qwen_row = {
            "Video_Name": siradaki_video,
            "Prompt_Stratejisi": prompt_name,
            "mIoU_Skoru": round(qwen_miou, 4),
            "Gercek_Degerler_GT": format_gt_data(gt_data),
            "AI_Tahminleri": format_pred_data(qwen_json),
            "Tahmin_Sayisi": len(qwen_json),
            "Tarih": timestamp
        }
        save_to_csv(qwen_csv, qwen_row)
        console.print(f"[green]>> Qwen {prompt_name} sonucu V2 CSV'ye kaydedildi (mIoU: {qwen_miou:.2f})[/green]")

    analiz_durumu[siradaki_video] = "Tamamlandi"
    with open(state_file, "w") as f:
        json.dump(analiz_durumu, f)
        
    try:
        if os.path.exists(siradaki_video): os.remove(siradaki_video)
        if os.path.exists(csv_name): os.remove(csv_name)
    except Exception as e:
        console.print(f"[yellow]Uyarı: Temizlik yapılamadı, dosya başka bir programda açık olabilir ({e})[/yellow]")
    
    islenen_video_sayisi += 1
    console.print(f"\n[bold green]✅ {siradaki_video} BİTTİ VE SİLİNDİ. (Oturum: {islenen_video_sayisi}/{MAX_RUN_LIMIT})[/bold green]")
