# 🐄 Türkçe Çiftlik Hayvanı Hastalık Teşhis Asistanı

> **Small Language Models for Turkish NLP: A Fine-Tuning Benchmark**  
> Selçuk Üniversitesi — Lisansüstü NLP Projesi

## 📌 Proje Özeti

Bu proje, Türkiye'nin kırsal bölgelerinde veteriner erişiminin sınırlı olduğu koşullarda çiftçilere destek sağlamak amacıyla geliştirilmiştir. Çiftçinin doğal Türkçe ile tarif ettiği hayvan belirtilerinden yola çıkarak iki görev gerçekleştirilmektedir:

1. **Hastalık Sınıflandırması** — 12 hastalık kategorisinden birinin tahmini
2. **Aciliyet Sınıflandırması** — Yeşil / Sarı / Kırmızı

> ⚠️ **Etik Not:** Bu sistem kesin veteriner tanısı koymaz. Yalnızca ön bilgilendirme ve yönlendirme aracıdır.

---

## 🔬 Modeller

| Model | Parametre | Geliştirici | Accuracy | Macro-F1 | Eğitim Süresi |
|-------|-----------|-------------|----------|----------|---------------|
| SmolLM2-360M | 360M | HuggingFace | 1.0000 | 1.0000 | 10.7 dk |
| TinyLlama-1.1B | 1.1B | Meta | 1.0000 | 1.0000 | 25.0 dk |
| Qwen2.5-1.5B | 1.5B | Alibaba | 1.0000 | 1.0000 | 32.7 dk |
| Gemma-2-2B | 2.6B | Google | 0.9912 | 0.9916 | 53.3 dk |

**Fine-Tuning Yöntemi:** LoRA (r=8, alpha=16, dropout=0.1)  
**Seed:** 42 (tekrarlanabilirlik)  
**Veri Bölme:** %80 train / %10 val / %10 test

---

## 📊 Zero-Shot vs Fine-Tuned

| Model | Zero-Shot Acc | Fine-Tuned Acc | İyileşme |
|-------|--------------|----------------|----------|
| SmolLM2-360M | 0.10 | 1.00 | +0.90 |
| TinyLlama-1.1B | 0.02 | 1.00 | +0.98 |
| Qwen2.5-1.5B | 0.18 | 1.00 | +0.82 |
| Gemma-2-2B | 0.15 | 0.99 | +0.84 |

---

## 📁 Dosya Yapısı

```
├── livestock_3model_FINAL.ipynb   # SmolLM2 + TinyLlama + Qwen eğitim kodu
├── livestock_gemma_FINAL.ipynb    # Gemma 2 2B eğitim kodu (ayrı ortam)
├── dataset_v2.csv                 # Türkçe veri seti (2280 örnek)
├── requirements.txt               
└── README.md
```

---

## 🗂️ Veri Seti

- **Boyut:** 2.280 etiketli Türkçe metin örneği
- **Kaynak:** Merck Veterinary Manual, NADIS, OIE/WOAH referanslı şablon tabanlı üretim
- **Hayvan türleri:** Sığır, Koyun, Keçi
- **Hastalık kategorileri:** 12 sınıf
- **Aciliyet seviyeleri:** Yeşil / Sarı / Kırmızı
- **Lisans:** CC BY 4.0

---

## 🚀 Kurulum ve Çalıştırma

### 3 Model (SmolLM2, TinyLlama, Qwen)
```bash
# Google Colab (T4 GPU) önerilir
# 1. livestock_3model_FINAL.ipynb dosyasını Colab'a yükle
# 2. dataset_v2.csv dosyasını sol panelden yükle
# 3. Hücre 2'yi çalıştır → kernel restart → Hücre 2'yi SİL → Run All
```

### Gemma 2 2B
```bash
# ⚠️ ~10GB RAM gerektirir — Colab Pro veya harici GPU önerilir
# 1. livestock_gemma_FINAL.ipynb dosyasını Colab'a yükle
# 2. dataset_v2.csv dosyasını sol panelden yükle
# 3. HF Token: huggingface.co > Settings > Access Tokens
#    Colab Secrets > HF_TOKEN olarak ekle
# 4. Gemma lisansını kabul et: huggingface.co/google/gemma-2-2b-it
# 5. Hücre 2'yi çalıştır → kernel restart → Hücre 2'yi SİL → Run All
```

### GEREKLİLİKLER
```bash
pip install -r requirements.txt
```

---

## ⚙️ LoRA Konfigürasyonu

```python
LoraConfig(
    task_type=TaskType.SEQ_CLS,
    r=8,              # rank
    lora_alpha=16,    # alpha = 2×rank
    lora_dropout=0.1,
    bias='none',
    target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj'],
)
```

---

## 📝 Notlar

- **Gemma 2 2B**, diğer 3 modelden farklı transformers versiyonu gerektirdiği için ayrı notebook'ta tutulmuştur (transformers==4.49.0 vs 4.44.0)
- Tüm deneyler Google Colab T4 GPU ortamında gerçekleştirilmiştir
- Benchmark protokolüne uygun olarak her deney seed=42 ile çalıştırılmıştır

---

## 👤 Yazar

**Mustafa Koşan**  
Selçuk Üniversitesi
