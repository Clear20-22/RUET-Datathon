# অন্বেষণ Datathon: পরিকল্পনা ও ফলাফল (হালনাগাদ: ১২ ডিসেম্বর, সন্ধ্যা)

বিস্তারিত সংখ্যা, run-এর অবস্থা আর কাজের নিয়ম: [NEXT_STEPS.md](NEXT_STEPS.md)।

## সীমাবদ্ধতা
- **Deadline ১২ ডিসেম্বর ২৩:৫৯।** দিনে ৪টা submission। Kaggle-এর দিন শুরু হয় বাংলাদেশ সময় সকাল ৬টায়।
- **সব training আর inference Kaggle-এ।** Final inference Internet ছাড়া, **একটা ১২ ঘণ্টার session-এ**। Model, adapter আর জ্ঞানভান্ডার যুক্ত থাকে Kaggle Input হিসেবে।
- **GPU: T4 ×2, প্রতি account-এ সপ্তাহে ৩০ ঘণ্টা।** দুটো account: আপনার আর বন্ধুর (surayajannatmim, টিমের সদস্য)। প্রতিটা run-এ দুটো GPU-ই ব্যবহার হয়।
- **বিচার:** hidden test ৩০%, private LB ২০%, public LB ১০%, innovation ১৫%, presentation ১৫%, paper ১০%।

## Data ব্যবহার
- Train ২৯৭৬টা প্রশ্ন। ৮০% (২৩৮০) দিয়ে training, ২০% (৫৯৬) **holdout**, যা কখনো training-এ যায় না (qtype অনুযায়ী ভাগ, md5 দিয়ে যাচাই)।
- Holdout দিয়ে তিনটে কাজ হয়: সিদ্ধান্ত নেওয়া, stacker-এর ওজন শেখা, আর paper-এর ablation।
- Train আর test-এর মিল: test-এর একটা ছবিও train-এ নেই, ৩৫৫টা প্রশ্নের লেখা এক (সাধারণ প্রশ্ন)। কাজে লাগানোর মতো কোনো leak নেই।

## মূল ফলাফল (holdout, ৫৯৬টা প্রশ্ন)
| পদ্ধতি | Accuracy |
|---|---|
| ছবি ছাড়া text model | 37.6% |
| Qwen3-VL-4B zero-shot / LoRA epoch 2 / + জ্ঞানভান্ডার | 55.9% / 68.6% / 69.3% |
| Qwen3-VL-8B zero-shot / LoRA epoch 2 | 61.1% / 71.0% |
| Qwen3-VL-30B-A3B / 32B (AWQ, zero-shot) | 67.8% / 67.6% |
| Qwen3.5-9B / Qwen3.8-27B (zero-shot) | 69.8% / 69.5% |
| Gemma-4-31B zero-shot (4-bit) | 79.7% |
| **Gemma-4-31B QLoRA, ১ epoch** | **81.9%** |
| Stack: Gemma zero-shot + LoRA-4B+জ্ঞানভান্ডার + text | 82.4% (CV) |

**শিক্ষা:**
- ছোট model-এ fine-tune সবচেয়ে বেশি কাজ করে: 4B-তে +১৩ পয়েন্ট। শুধু model বড় করলে (4B থেকে 8B) +৫।
- শক্তিশালী model-এ fine-tune-এর লাভ কম: Gemma-31B-এ +২.২ পয়েন্ট। Loss অনেক কমে (১.১৯ থেকে ০.৫৩), কিন্তু তার বেশিরভাগ উত্তরের format আর আত্মবিশ্বাস শেখা।
- জ্ঞানভান্ডার (বাংলা Wikipedia) 4B-তে +৩ পয়েন্ট দেয়, stack-এ +১.৮।
- সব model মিলিয়ে oracle (কোনো একটা ঠিক হলেই) ৯১.৮%। তাই বর্তমান model দিয়ে ৯০% প্রায় অসম্ভব।

**ভুলের বিশ্লেষণ (Gemma, ৪০টা নমুনা):**
- ৪০%: জ্ঞান (মানুষ, প্রতিষ্ঠাতা, নকশাকার, জেলা)
- ৩২%: ছবির সূক্ষ্ম জিনিস চেনা (মুড়ি না চিঁড়া, কাঁঠাল না বেল)
- ২৮%: ছবির লেখা পড়া (ব্যানার, নম্বরপ্লেট)
- Model ভুল করলেও খুব আত্মবিশ্বাসী (গড় ০.৯৬)। District প্রশ্নে সবচেয়ে দুর্বল (২১%)।

## Submission
| তারিখ | কী আছে | Holdout (stack CV) | Public LB |
|---|---|---|---|
| ৬ ডিসেম্বর | 8B + LoRA-4B + text | 70.3% | 71.99% |
| ৭ ডিসেম্বর | LoRA-8B + LoRA-4B+জ্ঞানভান্ডার + Qwen3.5-9B + text | 75.7% | 77.36% |
| ৭ ডিসেম্বর | Gemma-31B + LoRA-4B+জ্ঞানভান্ডার + text | 82.4% | **81.91%** |
| ১২ ডিসেম্বর | Fine-tuned Gemma (একা, বা stack) | চলছে | |

## সিদ্ধান্তের নিয়ম
- কোনো কিছু final-এ ঢোকে শুধু **holdout-এ ≥ +১ পয়েন্ট** দিলে। Holdout-এ noise প্রায় ±২%।
- Public LB-র পেছনে দৌড়াই না: সিদ্ধান্ত holdout দেখে।
- দুটো final submission: holdout-এ সেরাটা, আর একটা নিরাপদ বিকল্প।

## নিষিদ্ধ (মেনে চলি)
- Test-এর উত্তর hard-code করা, reverse image search, মুখ চিনে মানুষ শনাক্ত করা
- External AI API, inference-এর সময় Internet
- প্রথম আলো বা BanglaCLIP-এর ক্যাপশন, license অস্পষ্ট উৎস
- Model শুধু খোলা license-এর (Qwen3-VL: Apache-2.0; Gemma-4-এর license paper-এর আগে model card থেকে যাচাই করতে হবে)

## Onsite final-এর জন্য (১০ হাজার প্রশ্ন, ১২ ঘণ্টা)
- Fine-tuned Gemma একা (~৩.৯ সেকেন্ড/প্রশ্ন, ১০ হাজারে ~১০.৮ ঘণ্টা)। Stack সময়ে আঁটবে না।
- পুরো ২৯৭৬টা প্রশ্নে আবার train।
- পরীক্ষা করার মতো: বেশি resolution (লেখা পড়া আর সূক্ষ্ম জিনিসের ভুল কমাতে), জেলা আর পরিচিত স্থাপনার জ্ঞানভান্ডার।

## Paper-এর জন্য রেকর্ড
- Dataset বিশ্লেষণ: পক্ষপাত, ছবি ছাড়া কতদূর যাওয়া যায় (৩৭.৬%), train-test মিল
- Model তুলনা: 4B থেকে 31B, zero-shot বনাম fine-tune, stacking
- Ablation: LoRA, জ্ঞানভান্ডার, text prior
- ভুলের শ্রেণিবিভাগ আর অতি-আত্মবিশ্বাস
- ৩১B fine-tune ৩টা session-এ ভাগ করে (checkpoint আর resume), T4-এ ৪-bit
- উৎস: Wikipedia (CC BY-SA), model license
