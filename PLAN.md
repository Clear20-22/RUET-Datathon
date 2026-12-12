# অন্বেষণ Datathon: পরিকল্পনা (হালনাগাদ: ৬ ডিসেম্বর, রাত ০১:১৫)

## সীমাবদ্ধতা
- **Deadline ১২ ডিসেম্বর।** দিনে ৪টা submission। Kaggle-এর দিন শুরু হয় UTC রাত ১২টায়, অর্থাৎ বাংলাদেশ সময় সকাল ৬টায়।
- **সব training আর inference Kaggle-এ।** Final inference চলবে **Internet ছাড়া**। Model, adapter আর জ্ঞানভান্ডার যুক্ত থাকবে Kaggle Input হিসেবে।
- **GPU: T4 ×2, প্রতি account-এ সপ্তাহে ~৩০ ঘণ্টা।** Quota গোনা হয় session-এর সময় ধরে, GPU-র সংখ্যা ধরে নয়।
  - দুটো account: আপনার, আর বন্ধুর (surayajannatmim, টিমের সদস্য)।
  - বন্ধুর account-এ এখন 8B LoRA চলছে।
- **প্রতিটা Kaggle run-এ দুটো GPU-ই ব্যবহার হবে।** তিনটে উপায়:
  - প্রশ্নগুলো দুই ভাগ করে দুটো process
  - দুটো আলাদা experiment একসাথে
  - বড় model দুই GPU-তে ভাগ করে
- **বিচার:**

  | অংশ | ওজন |
  |---|---|
  | Hidden test | ৩০% |
  | Private LB | ২০% |
  | Public LB | ১০% |
  | Innovation | ১৫% |
  | Presentation | ১৫% |
  | Paper | ১০% |

## Leaderboard (৬ ডিসেম্বর, রাত ১২টার পর)
| # | দল | Public LB |
|---|---|---|
| ১ | DU_Outliers | ৮৩.৫% |
| ২ | RUET_Attention_Heads | ৮৩.৫% |
| ৩ | Solo-uddin | ৮০.৬% |
| ৪ | Team_kua_buet | ৭৭.৪% |
| ৫ | rookieCoders | ৭৬.৮% |
| ১০ | CUET_AL_Masaar | ৭১.০% |

- আমাদের প্রথম submission-এর অনুমান ~৭০%, অর্থাৎ ~১০ নম্বরের আশেপাশে।
- শীর্ষ থেকে আমরা ~১৩ পয়েন্ট পিছিয়ে।
- সম্ভাব্য কারণ (অনুমান):
  - বড় model (32B বা 30B, 4-bit)
  - বড় model-এ fine-tune
  - ensemble
  - option ঘুরিয়ে বারবার জিজ্ঞাসা
- কেউ নিষিদ্ধ পদ্ধতি নিলে hidden test-এ notebook আবার চালানোর সময় ধরা পড়বে।

**Train আর test-এর মিল (৬ ডিসেম্বর যাচাই):**
- Test-এর একটা ছবিও train-এ হুবহু নেই।
- ৩৫৫টা প্রশ্নের লেখা train-এর সাথে হুবহু এক, তবে এগুলো সাধারণ প্রশ্ন।
- ৬০% test প্রশ্নে অন্তত একটা option train-এ আগে এসেছে।
- Holdout-এ ১১৮টা প্রশ্নে ঠিক একটা option আগে train-এ সঠিক উত্তর ছিল। শুধু সেটা বেছে নিলে ৫১% ঠিক হয়। LoRA এটা আগেই শেখে।
- তাই data-তে লুকোনো কোনো সহজ পথ নেই।

## ৬ ডিসেম্বরের কৌশল (আপনার সাথে ঠিক করা)
**লক্ষ্য:** ৭৫%-এর বেশি পেয়ে top ৫-এ ঢোকা। ৮৩%-এর জন্য বড় model পরীক্ষা করব, কিন্তু সব সময় তার ওপর বাজি ধরব না।

**মূল শিক্ষা:** Fine-tune 4B-কে ৫৫.৭% থেকে ৬৮.৬%-এ তুলেছে (+১৩ পয়েন্ট)। Fine-tune ছাড়া শুধু বড় model (8B) দিয়েছে মাত্র +৫.৪। তাই **fine-tune করা বড় model-ই সেরা পথ।**

1. **8B LoRA হবে মূল বাজি।**
   - এখন চলছে। Train-acc-এ 4B-এর চেয়ে ৪–৬ পয়েন্ট এগিয়ে।
   - Holdout-এ আনুমানিক ~৭২–৭৪% আশা করছি।
   - ভালো হলে পুরো data দিয়ে ২ epoch, সম্ভাব্য আরও +২–৩।
2. **বড় model-এর পরীক্ষা এগিয়ে আনা।**
   - 32B আর 30B-A3B, fine-tune ছাড়া, holdout-এ।
   - ~৭৫%-এর বেশি দিলে stack-এ যোগ হবে।
   - **32B fine-tune এখন না:** ১ epoch-এ ~১৩–১৭ ঘণ্টা লাগবে, ২ epoch-এ একটা account-এর পুরো সপ্তাহের quota। শুধু তখনই ভাবব, যখন fine-tune ছাড়া 32B, 8B LoRA-র চেয়ে ৫ পয়েন্টের বেশি ভালো।
3. **সস্তা লাভ:**
   - Option ঘুরিয়ে কয়েকবার জিজ্ঞাসা (`--perms`), সম্ভাব্য +১–২
   - পুরো data-তে 4B LoRA
   - 8B LoRA + 4B LoRA + text ensemble
4. **Public LB-র পেছনে দৌড়াব না।**
   - সিদ্ধান্ত নেব holdout দেখে। LB শুধু মিলিয়ে দেখার জন্য।
   - Final notebook-কে hidden test-এ Kaggle-এর সময়সীমার মধ্যে নিরাপদে শেষ হতে হবে। 32B যোগ করলে সময় বাড়বে।
5. **Paper আর presentation এখন থেকেই** (মোট নম্বরের ৪০%)। প্রতিটা পরীক্ষার ফল এই ফাইলে লিখে রাখা হচ্ছে।
6. **খোলা প্রশ্ন:** টিমে আর কোনো সদস্যের phone-verified Kaggle account আছে কি? থাকলে 32B পরীক্ষা সেখানে আলাদাভাবে একসাথে চালানো যায়।

## এখন পর্যন্ত (holdout ৫৯৬টা প্রশ্নে মাপা)
| পদ্ধতি | Accuracy |
|---|---|
| ছবি ছাড়া text model | 37.6% |
| Qwen3-VL-4B (zero-shot) | 55.7% |
| **Qwen3-VL-8B (zero-shot)** | **61.1%** (আগে ৩০১টা প্রশ্নে 59.5%) |
| 4B + text (stacking) | 61.6% |
| 8B + text (stacking) | 63.6% |
| LoRA 4B v4, epoch 1 | 66.6% |
| **LoRA 4B v4, epoch 2** | **68.6%** (base-এর চেয়ে +12.9); log-loss একটু খারাপ (0.82 থেকে 0.89), অর্থাৎ হালকা অতি-আত্মবিশ্বাস |
| LoRA epoch 2 + text (stacking) | 69.7% |
| **8B + LoRA-4B + text (stacking)** | **70.3%** (8B ছাড়া 69.7%, তাই 8B দেয় মাত্র +০.৬; ওজন ছোট, ০.০৮৬) |
| 8B + LoRA-4B, text ছাড়া (robust) | 68.7% |
| 8B LoRA, epoch 1 | ~০৩:১৫-এ জানা যাবে |

**প্রশ্নের ধরন অনুযায়ী (holdout):**

| ধরন | প্রশ্ন | 8B zero-shot | LoRA-4B epoch 2 |
|---|---|---|---|
| which | 261 | 60.5% | 69.0% |
| what | 217 | 65.4% | 70.0% |
| ocr | 35 | 65.7% | 74.3% |
| count | 15 | 46.7% | 73.3% |
| district | 14 | 7.1% | 35.7% |

- District সবচেয়ে দুর্বল। এটা জ্ঞানের অভাব, তাই জ্ঞানভান্ডার এখানে সাহায্য করতে পারে।
- 8B zero-shot-এ B আর C বেশি আসে। LoRA-র পরে অক্ষরের ঝোঁক চলে গেছে।

**8B LoRA বনাম 4B LoRA, training-এর সময় একই ধাপে train-acc:**

| ধাপ | 4B | 8B |
|---|---|---|
| ১০০–৫০০ | ০.৫৫২ | ০.৬১৬ |
| ৬০০–১১০০ | ০.৬২৮ | ০.৬৭২ |

Epoch 1-এ প্রতিটা প্রশ্ন model প্রথমবার দেখে, তাই এটা মোটামুটি নতুন প্রশ্নে পরীক্ষার মতো।

**Epoch 2 থেকে সিদ্ধান্ত:**
- Final-এ epoch 2 যাবে।
- পুরো data-তে আবার train করলে ২ epoch হবে।

**LoRA কোথায় সবচেয়ে বেশি শিখেছে:**

| প্রশ্ন | Base 4B | LoRA epoch 2 | লাভ |
|---|---|---|---|
| অন্তত একটা option আগে train-এ দেখা (৩৪৭টা) | ৪৭.৮% | ৬৪.৩% | +১৬.৫ |
| সব option নতুন (২৪৯টা) | ৬৬.৭% | ৭৪.৭% | +৮.০ |

**ভুলের বিশ্লেষণ (৩০টা নমুনা):**
- ৪০%: ছবি চেনার পর একটা তথ্য জানতে হয় (দল, প্রতিষ্ঠাতা, নকশাকার, জেলা, সাল)
- ৩৩%: গ্রামবাংলার জিনিসের নাম
- ২৩%: ছবি দেখায় ভুল

ভুলের ৭৩% জ্ঞানের অভাবে। তাই জ্ঞানভান্ডার (RAG) আর বড় model, দুটোই পরীক্ষা করব।

## কী তৈরি, কী চলছে
| কাজ | Account | অবস্থা |
|---|---|---|
| LoRA 4B v4 | আপনার | শেষ। Epoch 2: ৬৮.৬%। |
| Final notebook (প্রথম submission) | আপনার | শেষ (০২:০০)। Submit করা হয়েছে: public LB **৭১.৯৯%**। |
| 8B LoRA, session 1 (epoch 1) | বন্ধুর | চলছে। ০১:০৫-এ ১১০০/২৩৮০, ৫.১ সেকেন্ড/প্রশ্ন। Holdout ফল ~০৩:১৫। |
| জ্ঞানভান্ডার: বাংলা Wikipedia-র নিবন্ধের শুরুর অংশ | আপনার | Kaggle dataset তৈরি (ruet-kb-bnwiki-leads)। ৩১% option-এর তথ্য মেলে। |
| RAG holdout notebook (push_rag) | আপনার | চলছে (version 2, ০২:০৫ থেকে, ~১.২ ঘণ্টা)। |

জ্ঞানভান্ডার ঠিক কঠিন প্রশ্নগুলোতেই তথ্য পায়। Base 4B-এর holdout accuracy:

| যতগুলো option-এর তথ্য মেলে | Accuracy |
|---|---|
| একটাও না | ৬৭% |
| ২টা বা তার বেশি | ৪১% |

## সামনের কাজ (ক্রম অনুযায়ী)
1. **প্রথম submission (~০২:১০)**
   - `submission.csv` যাচাই করে submit (অনুমতি আগেই দেওয়া)।
   - LB ফল holdout-এর পাশে লিখে রাখা।
   - Stack-এ 8B ≥ +১ পয়েন্ট না দিলে পরের final থেকে zero-shot 8B বাদ।
2. **RAG holdout run** (আপনার account, ~০২:১৫ থেকে ~০৩:৩০)
   - 4B, LoRA-4B আর 8B: জ্ঞানভান্ডারসহ আর ছাড়া।
   - **সিদ্ধান্ত:** ≥ +১ পয়েন্ট দিলে যোগ হবে।
3. **8B LoRA, session 2 (epoch 2)** (বন্ধুর account, ~০৩:২০ থেকে ~০৭:০০)
   - Epoch 1-এর ফল দেখেই সাথে সাথে চালু।
   - **সিদ্ধান্ত:** LoRA-4B-এর চেয়ে ≥ +২ পয়েন্ট দিলে মূল model।
4. **32B আর 30B-A3B, zero-shot, holdout-এ** (আপনার account, সকালে, ~১–১.৫ ঘণ্টা)
   - চলবে vLLM tensor parallel দিয়ে, দুই GPU একসাথে।
   - RAG চলার সময় notebook বানানো হবে।
   - মাপব accuracy আর প্রতি প্রশ্নে কত সেকেন্ড।
5. **পুরো data-তে 8B LoRA, ২ epoch** (বন্ধুর account, ~০৭:০০ থেকে ~১৬:০০)
   - শুধু ধাপ ৩-এর শর্ত পূরণ হলে।
   - তারপর adapter আপনার account-এ private dataset হিসেবে আনা।
6. **পুরো data-তে 4B LoRA** (GPU0), আর জ্ঞানভান্ডারসহ LoRA (GPU1, শুধু RAG লাভ দিলে)। চলবে আপনার account-এ।
7. **Option ঘুরিয়ে বারবার জিজ্ঞাসা (`--perms`)**: holdout-এ মেপে দেখা। ≥ +১ দিলে final-এ।
8. **নতুন final notebook**: 8B LoRA + 4B LoRA + text (+ 32B / জ্ঞানভান্ডার, যেটা পাস করে)। দ্বিতীয় submission।
9. **Final run আর freeze।**

## দিনভিত্তিক পরিকল্পনা
| দিন | আপনার account | বন্ধুর account | GPU ছাড়া |
|---|---|---|---|
| **৬** | প্রথম submission, তারপর RAG, তারপর 32B / 30B-A3B পরীক্ষা, তারপর পুরো data-তে 4B LoRA | 8B LoRA epoch 1 ও 2, তারপর পুরো data-তে 8B LoRA | ফল বিশ্লেষণ, paper-এর খসড়া শুরু |
| **৭** | নতুন final notebook (8B LoRA + 4B LoRA + text), দ্বিতীয় submission; `--perms` পরীক্ষা | 32B fine-tune শুধু শর্ত পূরণ হলে; নইলে quota বাঁচিয়ে রাখা | ভুলের নতুন বিশ্লেষণ |
| **৮–৯** | সেরা সমন্বয় দিয়ে final run, submission | প্রয়োজন হলে বাড়তি run | Paper আর slides |
| **১০** | Final run: দুটো final submission বাছাই | | Notebook পরিষ্কার, reproducibility যাচাই |
| **১১** | Buffer: আবার চালানো বা ছোট উন্নতি | | |
| **১২** | ঝুঁকি না নেওয়া, শুধু নিরাপদ submission | | Final checkpoint freeze (onsite final-এর জন্য) |

**Quota-র হিসাব (আনুমানিক):**
- বন্ধুর account: ৩.৭ + ৩.৭ + ৯ = ~১৬ ঘণ্টা, ৩০-এর মধ্যে।
- আপনার account: final (৩.৫) + RAG (১.২) + 32B পরীক্ষা (~১.৫) + পুরো data-তে 4B (~৪) + পরের final run (~৪) = ~১৪ ঘণ্টা।

## Data ব্যবহার
- **Experiment:** LoRA train হয় ৮০% (২৩৮০) দিয়ে। বাকি ২০% (৫৯৬) holdout, যেটা কখনো training-এ যায় না। দুই model-এ (4B, 8B) একই holdout, md5 দিয়ে যাচাই করা।
- Holdout দিয়ে ৩টা কাজ:
  - সিদ্ধান্ত নেওয়া (epoch, RAG, 32B)
  - Stacker-এর ওজন শেখা
  - Paper-এর ablation
- **Stacker শেখে শুধু holdout-এর ৫৯৬টা প্রশ্নে**, কারণ বাকিগুলো LoRA আগেই দেখেছে। Text model-এর ফল নেওয়া হয় cross-validation দিয়ে।
- **Final:**
  - Model পুরো ২৯৭৬টা প্রশ্নে আবার train হবে।
  - Stacker-এর ওজন নেওয়া হবে ৮০%-এ train করা model-এর holdout ফল থেকে।

## সিদ্ধান্তের নিয়ম
- কোনো কিছু final-এ ঢুকবে শুধু **holdout-এ ≥ +১ পয়েন্ট** দিলে।
- 8B LoRA মূল model হবে শুধু **LoRA-4B-এর চেয়ে ≥ +২ পয়েন্ট** দিলে।
- 32B (zero-shot) stack-এ ঢুকবে শুধু **stack-এ ≥ +১ পয়েন্ট** দিলে। 32B fine-tune শুধু **8B LoRA-র চেয়ে > +৫ পয়েন্ট** দিলে।
- Holdout ৫৯৬টা প্রশ্নে noise প্রায় ±২%। তাই ছোট লাভের ক্ষেত্রে সাবধান থাকব।
- **দুটো final submission:**
  1. Holdout-এ সেরা
  2. "Robust": text model-এর ওপর কম নির্ভর করে, hidden test-এর জন্য নিরাপদ
- প্রতিটা submission-এর holdout ফল আর LB ফল নিচের টেবিলে লিখে রাখব।

## Submission-এর হিসাব
| তারিখ | ফাইল | কী আছে | Holdout (stack CV) | Public LB |
|---|---|---|---|---|
| ৬ ডিসেম্বর ০২:০৪ | submission.csv (ruet-final v4) | 8B + LoRA-4B ep2 + text | 70.3% | **71.99%** (তখন ~৭ নম্বর) |

## নিষিদ্ধ (মেনে চলব)
- Test-এর উত্তর hard-code করা
- Reverse image search
- প্রথম আলো বা BanglaCLIP-এর ক্যাপশন ব্যবহার
- মুখ চিনে মানুষ শনাক্ত করা
- External AI API, inference-এর সময় Internet
- License অস্পষ্ট এমন উৎস (যেমন Banglapedia, যাচাই না করে)
- Model শুধু খোলা license-এর: Qwen3-VL 4B, 8B, 32B আর 30B-A3B, সবই Apache-2.0।

## Paper ও onsite final-এর জন্য রেকর্ড রাখা
- **Dataset বিশ্লেষণ:**
  - পক্ষপাত
  - ছবি ছাড়া কতদূর যাওয়া যায় (text model ৩৭.৬%)
  - Train আর test-এর মিল (ওপরে)
- **Model তুলনা:** 4B, 8B, 32B, LoRA আর stacking
- **মূল ফল:** fine-tune (+১৩) model বড় করার (+৫.৪) চেয়ে অনেক বেশি কাজ করে
- **ভুলের শ্রেণিবিভাগ**
- **Ablation (কোন অংশ কতটা যোগ করে):**
  - LoRA
  - জ্ঞানভান্ডার, কতগুলো option-এর তথ্য মিলল সেই ভাগ অনুযায়ী
  - Option ঘুরিয়ে জিজ্ঞাসা
- **উৎস:** Wikipedia (CC BY-SA), Wikidata (CC0), model license (Apache-2.0)
