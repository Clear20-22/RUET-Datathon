# অন্বেষণ Datathon: চূড়ান্ত পরিকল্পনা (৫–১২ ডিসেম্বর ২০২৬)

## সীমাবদ্ধতা
- **Deadline ১২ ডিসেম্বর।** দিনে ৪টা submission। Team merge না হওয়া পর্যন্ত কোনো submission নয়।
- **সব training আর inference হবে Kaggle-এ।** Final inference চলবে **Internet ছাড়া**। Model, adapter আর জ্ঞানভান্ডার যুক্ত থাকবে Kaggle Input হিসেবে।
- **GPU: T4 ×2, প্রতিটা account-এ সপ্তাহে ~৩০ ঘণ্টা।** Team-এর প্রতিজন সদস্যের quota আলাদা, তাই সমান্তরালে experiment চালানো যায়।
- **বিচার:** hidden test ৩০%, private LB ২০%, public LB ১০%, innovation ১৫%, presentation ১৫%, paper ১০%। নতুন data-তে ভালো করাই সবচেয়ে গুরুত্বপূর্ণ।

## এখন পর্যন্ত (holdout বা validation-এ মাপা)
| পদ্ধতি | Accuracy |
|---|---|
| ছবি ছাড়া text model | 37% |
| Qwen3-VL-8B (zero-shot) | 59.5% |
| 8B + 4B + text (stacking) | ~65% |
| LoRA 4B | চলছে |
| বাস্তবসম্মত সর্বোচ্চ (অনুমান) | ~70–75% |

**ভুলের বিশ্লেষণ (৩০টা নমুনা):**
- ৪০%: ছবি চেনার পর একটা তথ্য জানতে হয় (দল, প্রতিষ্ঠাতা, নকশাকার, জেলা, সাল)
- ৩৩%: গ্রামবাংলার জিনিসের নাম
- ২৩%: ছবি দেখায় ভুল
- **সিদ্ধান্ত:** জ্ঞানভান্ডার (RAG) আর fine-tune, দুটোই দরকার।

## তিনটা মূল কাজ
1. **LoRA fine-tune:** ছবি দেখা আর এই dataset-এর ধরন শেখানো।
2. **Offline জ্ঞানভান্ডার (RAG):**
   - উৎস: বাংলা Wikipedia (CC BY-SA) আর Wikidata (CC0)।
   - প্রতিটা option-এর জন্য প্রাসঙ্গিক তথ্য prompt-এ যোগ হবে।
   - ছবিতে লেখা থাকলে OCR করে পড়া।
3. **Stacking:** 8B, 4B-LoRA আর text model মিলিয়ে চূড়ান্ত সিদ্ধান্ত।

## দিনভিত্তিক পরিকল্পনা
| দিন | GPU-তে | GPU ছাড়া (আমি) |
|---|---|---|
| **৫ (আজ)** | LoRA 4B v1 (~৩–৪ ঘণ্টা) | Wikipedia জ্ঞানভান্ডার, train-এ কতটা কভার হয় তা মাপা |
| **৬** | Holdout-এ RAG যাচাই: 4B base আর LoRA, context সহ ও ছাড়া (~১ ঘণ্টা) | LoRA-র ফল বিশ্লেষণ, Wikidata তথ্য যোগ |
| **৬–৭** | **প্রথম submission** (8B + 4B-LoRA + text) | public LB আর holdout-এর ফল মেলে কিনা যাচাই |
| **৭–৮** | RAG কাজে লাগলে LoRA v2, retrieved context সহ train (~৪ ঘণ্টা) | Glossary-র মান বাড়ানো, ভুলের নতুন বিশ্লেষণ |
| **৯–১০** | Final run: সেরা সমন্বয় দিয়ে test (~৪ ঘণ্টা) | Stacker চূড়ান্ত করা, দুটো final submission বাছাই |
| **১১** | Buffer: আবার চালানো বা ছোট উন্নতি | Notebook পরিষ্কার করা, reproducibility যাচাই |
| **১২** | ঝুঁকি না নেওয়া, শুধু নিরাপদ submission | Final checkpoint freeze (onsite final-এর জন্য) |

## Data ব্যবহার
- **Experiment:** LoRA train হয় ৮০% (২৩৮০) দিয়ে। বাকি ২০% (৫৯৬) holdout, যেটা কখনো training-এ যায় না।
- Holdout দিয়ে ৩টা কাজ: সিদ্ধান্ত নেওয়া (epoch, RAG), stacker-এর ওজন শেখা, আর paper-এর ablation।
- **Final:** LoRA যদি base-এর চেয়ে ≥ +৩ পয়েন্ট দেয়, একই সেটিং দিয়ে **পুরো ২৯৭৬টা প্রশ্নে** আবার train (~৪ ঘণ্টা)। Stacker-এর ওজন নেওয়া হবে ৮০% model-এর holdout ফল থেকে।

## সিদ্ধান্তের নিয়ম
- কোনো কিছু final-এ ঢুকবে শুধু **holdout-এ ≥ +১ পয়েন্ট** দিলে।
- Holdout ৫৯৬টা প্রশ্নে noise প্রায় ±২%। তাই ছোট লাভের ক্ষেত্রে সাবধান থাকব।
- **দুটো final submission:**
  1. Holdout-এ সেরা
  2. "Robust": text model-এর উপর কম নির্ভর করে, hidden test-এর জন্য নিরাপদ
- প্রতিটা submission-এর holdout ফল আর LB ফল একটা টেবিলে লিখে রাখব।

## নিষিদ্ধ (মেনে চলব)
- Test-এর উত্তর hard-code করা, reverse image search, প্রথম আলো বা BanglaCLIP-এর ক্যাপশন ব্যবহার, মুখ চিনে মানুষ শনাক্ত করা
- External AI API, inference-এর সময় Internet
- License অস্পষ্ট এমন উৎস (যেমন Banglapedia, যাচাই না করে)

## Paper ও onsite final-এর জন্য রেকর্ড রাখা
- Dataset বিশ্লেষণ: পক্ষপাত, ছবি ছাড়া কতদূর যায়, নতুন প্রশ্ন বনাম শ্রেণির প্রশ্ন
- Model তুলনা, stacking, ভুলের শ্রেণিবিভাগ
- LoRA আর RAG-এর ablation (কোন অংশ কতটা যোগ করে)
- উৎস: Wikipedia, Wikidata, model license (Apache-2.0)
