# Otonom Endüstriyel Video Segmentasyon Sistemi

Multimodal LLM'lerden ve ileri **prompt mühendisliği** stratejilerinden yararlanarak, endüstriyel üretim/montaj videoları üzerinde anlamsal akıl yürütme ile **katı JSON veri sözleşmesi (JSON Data Contracts)** formatında zaman damgalı eylem verileri çıkaran otonom video segmentasyon ve model karşılaştırma hattıdır.

---

## Temel Özellikler

- **Çoklu Multimodal LLM Desteği:** Google Gemini (`google-genai`) ve Alibaba Qwen-VL (`dashscope`) modelleri üzerinde aynı video veri setiyle paralel deney ve çıktı karşılaştırması
- **Prompt Mühendisliği Karşılaştırması:** **Zero-Shot**, **Few-Shot** ve **Temporal CoT (Chain-of-Thought)** stratejilerinin segmentasyon (`mIoU`) başarımını sistematik olarak ölçme
- **Katı JSON Çıktı & Dayanıklı Ayrıştırma:** Model yanıtlarından JSON sözleşmesine uygun zaman aralığı ve eylem etiketlerini otomatik ayıklama (`extract_json`)
- **Durum Yönetimi & Kaldığı Yerden Devam:** Uzun video/deney serilerinde `state/` JSON kayıtları ile kesintisiz devam edebilme
- **Son-İşleme & Görselleştirme:** `post_process_v2.py` ile çok satırlı zaman damgası çıktılarını yapılandırılmış aşama tablolarına dönüştürme ve `generate_chart.py` ile mIoU karşılaştırma grafiği üretme

---

## Kullanılan Teknolojiler

- **Dil & Veri İşleme:** Python, Pandas, NumPy
- **Multimodal LLM & API:** Google GenAI (Gemini), Alibaba DashScope (Qwen-VL), OpenAI istemcisi
- **Prompt Mühendisliği & Doğrulama:** Zero-Shot, Few-Shot, Temporal CoT, JSON Data Contracts, mIoU değerlendirme
- **CLI & Görselleştirme:** Rich, tqdm, python-dotenv, Matplotlib

---

## Kurulum ve Çalıştırma

1. Depoyu klonlayın ve dizine geçin:
   ```bash
   git clone https://github.com/Edanurkoroglu/autonomous-video-segmentation.git
   cd autonomous-video-segmentation
   ```

2. Sanal ortam oluşturup bağımlılıkları yükleyin:
   ```bash
   python -m venv venv
   venv\Scripts\activate      # Windows
   pip install -r requirements.txt
   ```

3. `.env.example` dosyasını `.env` olarak kopyalayıp API anahtarlarınızı ekleyin:
   ```env
   GEMINI_API_KEY="your-gemini-api-key"
   DASHSCOPE_API_KEY="your-dashscope-api-key"
   MAX_RUN_LIMIT=62
   ```

4. Hattı ve son-işleme scriptini çalıştırın:
   ```bash
   python avs_pipeline_v2.py
   python post_process_v2.py
   python generate_chart.py
   ```

---

## Proje Yapısı

```text
├── avs_pipeline_v2.py   # Güncel V2 multimodal video segmentasyon ve kıyaslama hattı
├── avs_pipeline.py      # V1 temel segmentasyon hattı
├── post_process_v2.py   # Çıktı CSV'lerini aşama bazlı tablolara dönüştüren son-işleme aracı
├── generate_chart.py    # Zero-Shot / Few-Shot / Temporal CoT mIoU karşılaştırma grafiği
├── results/             # V1 model karşılaştırma çıktıları (CSV)
├── resultsv2/           # V2 model karşılaştırma çıktıları (CSV)
├── state/               # Deney durum takip dosyaları (JSON)
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## Geliştirici

**Edanur Köroğlu** — AI/ML Researcher & Developer
