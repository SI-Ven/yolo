# YOLO Architecture — ឯកសារសិក្សាសម្រាប់ AI Student

**ពី YOLOv1 ដល់ YOLO26 និង YOLO27 (Preview) — ភ្ជាប់ជាមួយ Lab Exercise 1**

> **គោលបំណងនៃឯកសារនេះ**
>
> ឯកសារនេះពន្យល់ **YOLO (You Only Look Once)** និង **architecture** របស់វា ជាភាសាខ្មែរ ដោយរក្សាពាក្យបច្ចេកទេសសំខាន់ៗជាភាសាអង់គ្លេស។ វាត្រូវបានសរសេរសម្រាប់និស្សិត AI ដែលទើបចាប់ផ្តើមរៀន Computer Vision ហើយអាចប្រើជា **learning reference** មុននឹងសរសេររបាយការណ៍ផ្លូវការ។
>
> **ឯកសារកូដយោង:** `yolo/Lab Exercise1 Live Webcam Segmentation using YOLO.py`
>
> **កាលបរិច្ឆេទនៃការស្រាវជ្រាវ:** ថ្ងៃទី 13 ខែធ្នូ ឆ្នាំ 2026

---

## សេចក្តីសង្ខេបខ្លី (TL;DR)

| សំណួរ | ចម្លើយខ្លី |
|---|---|
| YOLO ជាអ្វី? | គ្រួសារ **one-stage object detector** ដែលទស្សន៍ទាយប្រអប់ និងថ្នាក់របស់វត្ថុពីរូបភាពក្នុង **single forward pass** តែម្តង។ |
| YOLO មាន architecture យ៉ាងដូចម្តេច? | ជាទូទៅ៖ **Input → Backbone → Neck → Head → Post-process → Output**។ |
| តើកូដរបស់លោកគ្រូប្រើ YOLO version ណា? | **YOLO26s-seg** (`yolo26s-seg.pt`) សម្រាប់ **instance segmentation**។ |
| តើ YOLO27 ជាអ្វី? | ជា **គ្រួសារ YOLO ជំនាន់បន្ទាប់** ដែល Ultralytics បានប្រកាសជា preview។ គិតត្រឹមខែធ្នូ 2026 **មិនទាន់មាន weights ឬ code សម្រាប់រត់ទេ**។ |
| តើឯកសារនេះគ្របដណ្តប់អ្វី? | ទ្រឹស្តី YOLO, ការវិវត្តន៍, សមាសភាគ architecture, ការគណនា, NMS, detection vs segmentation, និងការពន្យល់កូដជាក់ស្តែង។ |

> [!IMPORTANT]
> **ចំណាំសំខាន់អំពី «YOLO 27»**
>
> លោកគ្រូរបស់អ្នកបាននិយាយអំពី **YOLO27**។ នៅពេលសរសេរឯកសារនេះ (ថ្ងៃទី 13 ខែធ្នូ ឆ្នាំ 2026) YOLO27 គឺជា **unreleased preview**៖ Ultralytics រាយការណ៍ថានឹងចេញផ្សាយនៅ **ដើមឆ្នាំ 2027** ហើយ **weights, code និង package support មិនមាននៅឡើយទេ**។ ដូច្នេះ៖
>
> - កូដដែលបានផ្តល់ឱ្យ **រត់បានជាក់ស្តែង** គឺ **YOLO26s-seg**។
> - ឯកសារនេះពន្យល់ **YOLO26 លម្អិត** ព្រោះវាជា version ដែលកូដប្រើ និងជា version ចេញផ្សាយចុងក្រោយ។
> - ឯកសារនេះក៏មាន **ផ្នែក YOLO27 ដាច់ដោយឡែក** ដែលពន្យល់ architecture ដែលបានគ្រោងទុក និងបញ្ជាក់ច្បាស់ថាជា **preliminary information**។
> - ក្នុងរបាយការណ៍ផ្លូវការ អ្នកអាចនិយាយថា «កូដអនុវត្ត YOLO26 ខណៈ YOLO27 ជាជំនាន់បន្ទាប់ដែលកំពុងតែអភិវឌ្ឍ»។ នេះត្រឹមត្រូវជាងការអះអាងថាបានរត់ YOLO27។

---

## តារាងមាតិកា

- [1. YOLO ជាអ្វី?](#1-yolo-ជាអ្វី)
- [2. បញ្ហាដែល YOLO ដោះស្រាយ](#2-បញ្ហាដែល-yolo-ដោះស្រាយ)
- [3. មូលដ្ឋានគ្រឹះចាំបាច់](#3-មូលដ្ឋានគ្រឹះចាំបាច់)
- [4. YOLOv1 — គំរូដើម](#4-yolov1--គំរូដើម)
- [5. ការវិវត្តន៍នៃ YOLO (History)](#5-ការវិវត្តន៍នៃ-yolo-history)
- [6. YOLO Architecture ទូទៅ](#6-yolo-architecture-ទូទៅ)
- [7. Input — ការរៀបចំរូបភាព](#7-input--ការរៀបចំរូបភាព)
- [8. Backbone — ការស្រង់លក្ខណៈ](#8-backbone--ការស្រង់លក្ខណៈ)
- [9. Neck — ការរួមបញ្ចូលលក្ខណៈ](#9-neck--ការរួមបញ្ចូលលក្ខណៈ)
- [10. Head — ការទស្សន៍ទាយ](#10-head--ការទស្សន៍ទាយ)
- [11. ដំណើរការទិន្នន័យពេញលេញ (Data Flow)](#11-ដំណើរការទិន្នន័យពេញលេញ-data-flow)
- [12. Feature Extraction លម្អិត](#12-feature-extraction-លម្អិត)
- [13. Feature Fusion](#13-feature-fusion)
- [14. Bounding Box Prediction](#14-bounding-box-prediction)
- [15. Class Prediction](#15-class-prediction)
- [16. Confidence Score](#16-confidence-score)
- [17. Non-Maximum Suppression (NMS)](#17-non-maximum-suppression-nms)
- [18. Object Detection vs Image Segmentation](#18-object-detection-vs-image-segmentation)
- [19. YOLO26 លម្អិត](#19-yolo26-លម្អិត)
- [20. YOLO27 — អ្វីដែលគេដឹងនៅឡើយ](#20-yolo27--អ្វីដែលគេដឹងនៅឡើយ)
- [20A. Report-Ready Section — YOLO27 Architecture with YOLO26, Models and Parameters](#20a-report-ready-section--yolo27-architecture-with-yolo26-models-and-parameters)
- [21. ការពន្យល់កូដជាក់ស្តែង](#21-ការពន្យល់កូដជាក់ស្តែង)
- [22. គុណសម្បត្តិ និងគុណវិបត្តិ](#22-គុណសម្បត្តិ-និងគុណវិបត្តិ)
- [23. របៀបប្រើឯកសារនេះសម្រាប់ Assignment](#23-របៀបប្រើឯកសារនេះសម្រាប់-assignment)
- [24. Glossary — វាក្យសព្ទ](#24-glossary--វាក្យសព្ទ)
- [25. References](#25-references)
- [Appendix A — Formula Sheet](#appendix-a--formula-sheet)
- [Appendix B — Command Cheatsheet](#appendix-b--command-cheatsheet)

---

## 0. របៀបអានឯកសារនេះ

### 0.1 សញ្ញាសម្គាល់ដែលប្រើ

| សញ្ញា | អត្ថន័យ |
|---|---|
| **Backbone (បណ្តាញស្រង់លក្ខណៈ)** | ពាក្យបច្ចេកទេសអង់គ្លេស និងការពន្យល់ខ្មែរ |
| ✅ | លក្ខណៈដែលមានក្នុង version ជាក់លាក់ |
| ⚠️ | ចំណុចត្រូវប្រុងប្រយ័ត្ន ឬខុសគ្នាតាម version |
| 🧪 | ឧទាហរណ៍ ឬការពិសោធន៍ជាក់ស្តែង |
| 📌 | ចំណាំសម្រាប់ការយល់ច្បាស់ |

### 0.2 គោលការណ៍សរសេរ

1. **មិនអះអាងថា architecture មួយដូចគ្នាគ្រប់ version** — YOLOv1, YOLOv3, YOLOv8 និង YOLO26 មានភាពខុសគ្នាច្រើន។
2. **បែងចែកទ្រឹស្តី និងការអនុវត្ត** — អ្វីដែលកូដធ្វើ មិនមែនតំណាងឱ្យទាំងអស់នៃ architecture ទេ។
3. **ដកស្រង់ប្រភព** — សូមមើល [References](#25-references)។
4. **ភាសាខ្មែរងាយយល់** — ពន្យល់ពាក្យពិបាកដោយឧទាហរណ៍។

### 0.3 ដែនកំណត់នៃឯកសារ

- ខ្ញុំបានអានកូដ និងវិភាគវា ប៉ុន្តែ **មិនបានរត់កូដ** ក្នុង environment នេះទេ ព្រោះ package `ultralytics` មិនទាន់បានដំឡើង។ ការពន្យល់អំពីអ្វីដែលកូដធ្វើ ផ្អែកលើការអានកូដ និង API documentation ផ្លូវការ។
- លេខ benchmark ទាំងអស់មានប្រភពពី Ultralytics Docs ឬ research paper; វាអាចផ្លាស់ប្តូរតាម hardware, export format និង package version។
- YOLO27 ជា **preview**; ព័ត៌មានអំពីវាអាចផ្លាស់ប្តូរមុនពេលចេញផ្សាយផ្លូវការ។

---

## 1. YOLO ជាអ្វី?

### 1.1 និយមន័យ

**YOLO (You Only Look Once)** គឺជាគ្រួសារ (family) នៃ **object detection model** សម្រាប់ Computer Vision ដែលធ្វើការទស្សន៍ទាយ (predict) **ទីតាំង** និង **ថ្នាក់ (class)** របស់វត្ថុក្នុងរូបភាព ដោយប្រើ **ការឆ្លងកាត់បណ្តាញតែម្តង (single forward pass)**។

ពាក្យ «You Only Look Once» មានន័យថា បណ្តាញមិនចាំបាច់ពិនិត្យរូបភាពច្រើនដង ឬបំបែកជាជំហានច្រើន (region proposals → classification → refinement) ដូចជា detector បុរាណនោះទេ។ វាមើលរូបភាព **ម្តង** ហើយបញ្ចេញលទ្ធផលទាំងអស់ជាមួយគ្នា។

### 1.2 លទ្ធផលរបស់ YOLO

សម្រាប់វត្ថុមួយ លទ្ធផលធម្មតាមាន៖

| ធាតុ | អត្ថន័យ | ឧទាហរណ៍ |
|---|---|---|
| **Bounding Box** | ប្រអប់ព័ទ្ធជុំវិញវត្ថុ | `(x1, y1, x2, y2)` ជា pixel |
| **Class** | ប្រភេទវត្ថុ | `person`, `dog`, `car` |
| **Confidence** | ពិន្ទុជឿជាក់ | `0.87` |
| **Mask** (សម្រាប់ segmentation) | រូបរាងពិតរបស់វត្ថុ | តំបន់ pixel ក្នុងវត្ថុ |

ឧទាហរណ៍៖ ក្នុងរូបថតមួយ YOLO អាចរកឃើញ «មនុស្ស ២ នាក់ និងឆ្កែ ១» ដោយផ្តល់ប្រអប់ ឈ្មោះថ្នាក់ និងពិន្ទុជឿជាក់សម្រាប់វត្ថុនីមួយៗ។

```mermaid
flowchart LR
    IMG["រូបភាពបញ្ចូល<br/>Image 640×640×3"] --> NET["YOLO Network<br/>single forward pass"]
    NET --> OUT["Detections<br/>box + class + confidence"]
    OUT --> EX["ឧទាហរណ៍<br/>person 0.91<br/>dog 0.84"]
```

### 1.3 ហេតុអ្វីហៅថា «One-Stage»?

- **Two-stage detector** (ឧ. Faster R-CNN)៖ ដំណាក់កាលទី ១ បង្កើត **region proposals** (តំបន់ដែលអាចមានវត្ថុ) បន្ទាប់មកដំណាក់កាលទី ២ ធ្វើ classification និង refine ប្រអប់។
- **One-stage detector** (YOLO, SSD, RetinaNet)៖ ទស្សន៍ទាយ box និង class ដោយផ្ទាល់ពី feature map ដោយមិនចាំបាច់មាន proposal stage។

YOLO ជា one-stage detector ដែល **រួមបញ្ចូល** feature extraction, box prediction និង class prediction ក្នុងបណ្តាញតែមួយ ហើយអាច train **end-to-end** បាន។

---

## 2. បញ្ហាដែល YOLO ដោះស្រាយ

### 2.1 បញ្ហារបស់ pipeline បុរាណ

មុន YOLO ការរកឃើញវត្ថុជាញឹកញាប់ប្រើ pipeline ច្រើនដំណាក់កាល៖

```mermaid
flowchart LR
    A["រូបភាព"] --> B["Region proposals<br/>Selective Search / RPN"]
    B --> C["Feature extraction<br/>CNN"]
    C --> D["Classification<br/>SVM / softmax"]
    D --> E["Box refinement"]
    E --> F["NMS"]
    F --> G["លទ្ធផល"]
```

បញ្ហា៖

1. **យឺត** — ដំណាក់កាលនីមួយៗចំណាយពេល; R-CNN អាចយឺតជាង 40 វិនាទីក្នុងមួយរូបភាព។
2. **ពិបាក optimize** — សមាសភាគនីមួយៗត្រូវ train ដោយឡែក។
3. **មិនឃើញ context ទាំងមូល** — classifier មើលតែតំបន់តូចមួយ អាចច្រឡំ background ជាវត្ថុ។

### 2.2 វិធីដែល YOLO ដោះស្រាយ

YOLO បំប្លែងបញ្ហា detection ទៅជា **regression problem**៖

- បណ្តាញតែមួយអានរូបភាពទាំងមូល។
- បញ្ចេញ **bounding boxes** និង **class probabilities** ដោយផ្ទាល់។
- Train ដោយ **detection loss** តែមួយ ពីដើមដល់ចប់ (end-to-end)។
- មិនចាំបាច់មាន region proposal stage។

### 2.3 តារាងប្រៀបធៀប

| លក្ខណៈ | Two-stage (Faster R-CNN) | One-stage បុរាណ (SSD) | YOLO |
|---|---|---|---|
| ដំណាក់កាល | ២ ដំណាក់កាល | ១ ដំណាក់កាល | ១ ដំណាក់កាល |
| ល្បឿន | យឺតជាង | លឿន | លឿនបំផុតមួយ |
| ភាពជាក់លាក់ | ខ្ពស់ | មធ្យម | ខ្ពស់ (version ថ្មី) |
| Context ទាំងមូល | មានកំណត់ | មានកំណត់ | ឃើញរូបភាពទាំងមូល |
| ភាពសាមញ្ញ | ស្មុគស្មាញ | សាមញ្ញ | សាមញ្ញ |

> 📌 **សំខាន់៖** YOLO មិនមែន «ឈ្នះគ្រប់យ៉ាង» ទេ។ វាផ្តល់ **trade-off** ល្អរវាងល្បឿន និងភាពជាក់លាក់។ YOLOv1 មាន localization error ច្រើនជាង detector ខ្លះ ប៉ុន្តែមាន false positive លើ background តិចជាង។

---

## 3. មូលដ្ឋានគ្រឹះចាំបាច់

ផ្នែកនេះពន្យល់គំនិតដែលអ្នកត្រូវយល់ មុននឹងអាន architecture។ បើអ្នកយល់ផ្នែកនេះ ផ្នែកបន្ទាប់នឹងងាយស្រួលជាង។

### 3.1 រូបភាពជា Tensor

រូបភាពពណ៌មួយត្រូវបានតំណាងជា **tensor** ដែលមានទំហំ៖

```text
Height (H) × Width (W) × Channels (C)
```

- រូបភាព RGB មាន `C = 3` (ក្រហម, បៃតង, ខៀវ)។
- តម្លៃ pixel ធម្មតា `0–255`; មុនចូល model ត្រូវធ្វើ **normalization** ទៅ `0–1` (ឬ normalize តាម mean/std)។
- Model ទទួល input ជា **batch**: `(B, C, H, W)` ឧ. `(1, 3, 640, 640)`។

> 📌 OpenCV អានរូបភាពជា **BGR** ខណៈ YOLO/PyTorch រំពឹង **RGB**។ Ultralytics ដោះស្រាយការបំប្លែងនេះដោយស្វ័យប្រវត្តិនៅក្នុង preprocessing។

### 3.2 Convolution (ស្នូលនៃ Feature Extraction)

**Convolution** គឺជាប្រតិបត្តិការគណនាដែលយក **kernel** (តូច ឧ. 3×3) រអិលលើរូបភាព ដើម្បីគណនា **feature map**។

ទំហំ output គណនាដោយ៖

```text
O = floor((I + 2P − K) / S) + 1
```

ដែល៖

- `I` = ទំហំ input (H ឬ W)
- `K` = kernel size
- `P` = padding
- `S` = stride
- `O` = ទំហំ output

**ឧទាហរណ៍៖** input `80×80`, kernel `3×3`, padding `1`, stride `1` → output `80×80`។
បើ stride `2` → output `40×40`។

ចំនួន parameter ក្នុង convolution មួយ៖

```text
Params = K × K × C_in × C_out + C_out   (បើមាន bias)
```

**ឧទាហរណ៍៖** `3×3`, `C_in=64`, `C_out=128` → `3×3×64×128 + 128 = 73,856` parameters។

### 3.3 Feature Map, Stride និង Receptive Field

- **Feature map** = លទ្ធផលនៃ convolution។ វាតំណាងលក្ខណៈ (edges, colors, textures, shapes) នៅទីតាំងនីមួយៗ។
- **Stride** = ជំហានរអិលរបស់ kernel។ Stride ធំ → feature map តូច → ល្បឿនលឿន ប៉ុន្តែបាត់ព័ត៌មានលម្អិត។
- **Receptive field** = តំបន់នៃរូបភាពដើមដែល neuron មួយ «ឃើញ»។ កាន់តែជ្រៅ → receptive field កាន់តែធំ → អាចយល់វត្ថុធំ និង context។

ក្នុង YOLO លក្ខណៈត្រូវបានយកចេញពីច្រើនកម្រិត៖

| កម្រិត | Stride | ទំហំនៅ input 640 | លក្ខណៈ |
|---|---|---|---|
| **P1** | 2 | 320×320 | edges, colors លម្អិត |
| **P2** | 4 | 160×160 | textures, ព័ត៌មានលម្អិត |
| **P3** | 8 | 80×80 | ផ្នែកនៃវត្ថុ, វត្ថុតូច |
| **P4** | 16 | 40×40 | វត្ថុមធ្យម |
| **P5** | 32 | 20×20 | វត្ថុធំ, context |

### 3.4 Bounding Box Formats

ប្រអប់មួយមាន ៤ លេខ។ មានទម្រង់ច្រើន៖

| ទម្រង់ | អត្ថន័យ | ឧទាហរណ៍ |
|---|---|---|
| `xyxy` | ជ្រុងឆ្វេងលើ និងស្តាំក្រោម | `(100, 50, 300, 250)` |
| `xywh` | ចំណុចកណ្តាល + ទទឹង/កម្ពស់ | `(200, 150, 200, 200)` |
| `xywh` normalized | ចែកនឹងទំហំរូបភាព (0–1) | `(0.31, 0.23, 0.31, 0.31)` |
| `ltrb` | ចម្ងាយពីចំណុចកណ្តាលទៅ ៤ ជ្រុង | `(100, 100, 100, 100)` |

ក្នុង label សម្រាប់ training ជាទូទៅ YOLO ប្រើ **normalized xywh** ដូចជា៖

```text
<class_id> <x_center> <y_center> <width> <height>
0 0.5123 0.4410 0.2200 0.3500
```

### 3.5 IoU (Intersection over Union)

**IoU** វាស់ភាពត្រួតគ្នារវាងប្រអប់ពីរ៖

```text
IoU = Area of Intersection / Area of Union
```

```mermaid
flowchart LR
    A["Predicted Box"] --> C["Intersection"]
    B["Ground Truth Box"] --> C
    C --> D["IoU = Intersection / Union"]
```

- `IoU = 0` → មិនត្រួតគ្នា។
- `IoU = 1` → ត្រួតគ្នាទាំងស្រុង។
- ក្នុង detection ជាទូទៅ `IoU ≥ 0.5` ចាត់ទុកថា detection ត្រឹមត្រូវ (សម្រាប់ mAP50)។

**ឧទាហរណ៍៖** ប្រអប់ A `(0,0,10,10)` និង B `(5,0,15,10)`។
Intersection = `5×10 = 50`; Union = `100 + 100 − 50 = 150`; IoU = `50/150 ≈ 0.33`។

### 3.6 Precision, Recall, AP និង mAP

| ពាក្យ | អត្ថន័យ | សំណួរ |
|---|---|---|
| **True Positive (TP)** | រកឃើញត្រូវ និង class ត្រូវ | តើ detection នេះត្រូវទេ? |
| **False Positive (FP)** | រកឃើញខុស (មិនមានវត្ថុ ឬ class ខុស) | តើការរកឃើញនេះជាការភាន់? |
| **False Negative (FN)** | មានវត្ថុ ប៉ុន្តែរកមិនឃើញ | តើខកខានវត្ថុអ្វី? |
| **Precision** | TP / (TP + FP) | ក្នុងចំណោមអ្វីដែលរកឃើញ តើប៉ុន្មានត្រូវ? |
| **Recall** | TP / (TP + FN) | ក្នុងចំណោមវត្ថុពិត តើរកឃើញប៉ុន្មាន? |
| **AP** | ផ្ទៃក្រោម Precision–Recall curve | គុណភាពសម្រាប់ class មួយ |
| **mAP** | មធ្យម AP លើគ្រប់ class | គុណភាពសម្រាប់ model |

- **mAP@0.5** = mAP នៅ IoU threshold 0.5។
- **mAP@0.5:0.95** = មធ្យម mAP នៅ IoU 0.50, 0.55, …, 0.95 (កំណត់តឹងជាង)។

> 📌 ក្នុងឯកសារ Ultralytics លេខ `mAP50-95` គឺជារឿងធម្មតាបំផុតដែលគេរាយការណ៍។ វាតឹងជាង `mAP50` ព្រោះត្រូវការ localization ត្រឹមត្រូវជាង។

### 3.7 Anchor-based vs Anchor-free vs Query-based

| ប្រភេទ | គំនិត | ឧទាហរណ៍ |
|---|---|---|
| **Anchor-based** | កំណត់ anchor boxes ជាមុន (ទំហំ/សមាមាត្រ) ហើយទស្សន៍ទាយ offset ពី anchor | YOLOv2–v7, v4, v5 |
| **Anchor-free** | ទស្សន៍ទាយដោយផ្ទាល់ពីចំណុច (grid cell) ទៅ ៤ ជ្រុងនៃប្រអប់ | YOLOv8, YOLO11, YOLO26 |
| **Query-based** | ប្រើ learnable object queries + transformer decoder ដើម្បីបញ្ចេញ detection | DETR, YOLO27 M/L (គ្រោងទុក) |

**Anchor** គឺជាប្រអប់គំរូដែលជួយឱ្យ model ចាប់ផ្តើមទស្សន៍ទាយ។ វាដូចជា «template» នៃទំហំវត្ថុផ្សេងៗ។

### 3.8 Label Assignment

ពេល train យើងត្រូវដឹងថា **prediction ណា** ទទួលខុសត្រូវលើ **ground-truth box ណា**។ ដំណើរការនេះហៅថា **label assignment**។

- **One-to-many**៖ prediction ច្រើនអាចភ្ជាប់ទៅវត្ថុតែមួយ → supervision សម្បូរជាង → រៀនលឿន។
- **One-to-one**៖ prediction តែមួយភ្ជាប់ទៅវត្ថុតែមួយ → មិនចាំបាច់ NMS → inference សាមញ្ញ។
- **TAL (Task-Aligned Learning)**៖ ជ្រើស candidate ដោយផ្អែកលើទាំងគុណភាព classification និង localization។ ត្រូវបានប្រើក្នុង YOLOv8 ឡើងទៅ។

YOLO26 ប្រើ **dual assignment**៖ one-to-many សម្រាប់ training សម្បូរព័ត៌មាន និង one-to-one សម្រាប់ NMS-free inference។

### 3.9 NMS ជាមូលដ្ឋាន

បណ្តាញអាចទស្សន៍ទាយប្រអប់ច្រើនសម្រាប់វត្ថុតែមួយ (ឧ. grid cell ជាប់គ្នា)។ **NMS** ជាវិធីលុបប្រអប់ស្ទួន ដោយរក្សាប្រអប់ដែលមានពិន្ទុខ្ពស់បំផុត។ យើងនឹងពន្យល់លម្អិតនៅ [ផ្នែក 17](#17-non-maximum-suppression-nms)។

---

## 4. YOLOv1 — គំរូដើម

YOLOv1 ត្រូវបានណែនាំដោយ Joseph Redmon និងក្រុមក្នុងឆ្នាំ 2015 (arXiv) និងចេញផ្សាយនៅ CVPR 2016។ ការយល់ YOLOv1 ជួយឱ្យអ្នកយល់គំនិតមូលដ្ឋានទាំងអស់ ទោះបីជា version ថ្មីខុសគ្នាច្រើនក៏ដោយ។

### 4.1 គំនិត Grid

YOLOv1 បែងចែករូបភាពជា **grid** ទំហំ `S × S`។ បើចំណុចកណ្តាលនៃវត្ថុធ្លាក់ក្នុង cell ណា cell នោះ **ទទួលខុសត្រូវ** លើវត្ថុនោះ។

សម្រាប់ Pascal VOC៖

- `S = 7` → grid `7×7`
- `B = 2` → ប្រអប់ ២ ក្នុងមួយ cell
- `C = 20` → ថ្នាក់ ២០

ក្នុង cell មួយ បណ្តាញទស្សន៍ទាយ៖

- ប្រអប់ `B` ដែលមួយៗមាន `(x, y, w, h, confidence)` → `2 × 5 = 10` លេខ
- class probabilities `C = 20` លេខ

ដូច្នេះ tensor លទ្ធផលមានទំហំ៖

```text
S × S × (B × 5 + C)
= 7 × 7 × (2 × 5 + 20)
= 7 × 7 × 30
```

គឺ **7×7×30 = 1,470** លេខ។

```mermaid
flowchart LR
    A["Input<br/>448×448×3"] --> B["24 Conv Layers"]
    B --> C["2 Fully Connected Layers"]
    C --> D["7×7×30 Tensor"]
    D --> E["7×7 grid<br/>cell នីមួយៗ:<br/>2 boxes × 5 + 20 classes"]
```

### 4.2 អត្ថន័យនៃលេខក្នុង Tensor

| លេខ | អត្ថន័យ |
|---|---|
| `x, y` | ចំណុចកណ្តាលប្រអប់ ទាក់ទងនឹង cell (0–1) |
| `w, h` | ទទឹង/កម្ពស់ ទាក់ទងនឹងរូបភាពទាំងមូល (0–1) |
| `confidence` | `Pr(Object) × IoU(pred, truth)` |
| `class probs` | `Pr(Class_i given Object)` — ប្រូបាប៊ីលីតេថ្នាក់ ដោយដឹងថាមានវត្ថុ |

**ពិន្ទុចុងក្រោយ** សម្រាប់ប្រអប់មួយ៖

```text
Score(class_i) = Pr(Class_i | Object) × Pr(Object) × IoU
              = Pr(Class_i) × IoU
```

### 4.3 Network Design

- **24 convolutional layers + 2 fully connected layers**
- បំផុសគំនិតពី GoogLeNet
- ប្រើ `1×1` reduction layers និង `3×3` convolutions
- Input detection៖ `448×448`
- Pretrain លើ ImageNet នៅ `224×224` បន្ទាប់មកបង្កើន resolution
- Activation៖ **Leaky ReLU** (លើកលែង layer ចុងក្រោយប្រើ linear)
- Fast YOLO៖ 9 conv layers (លឿនជាង តែភាពជាក់លាក់ទាបជាង)

### 4.4 Loss Function

YOLOv1 ប្រើ **sum-squared error** ដែលមាន ៥ ផ្នែក៖

1. Localization loss សម្រាប់ `x, y`
2. Localization loss សម្រាប់ `w, h` (ប្រើ `sqrt` ដើម្បីកុំឱ្យប្រអប់ធំគ្របដណ្តប់)
3. Confidence loss សម្រាប់ប្រអប់ដែលមានវត្ថុ
4. Confidence loss សម្រាប់ប្រអប់ដែលគ្មានវត្ថុ
5. Classification loss

ដើម្បីដោះស្រាយ class imbalance (cell ភាគច្រើនគ្មានវត្ថុ) គេប្រើ៖

```text
λ_coord = 5.0
λ_noobj = 0.5
```

ពោលគឺ ទណ្ឌ localization ត្រូវបានបង្កើន ហើយទណ្ឌ confidence លើ cell ទំនេរត្រូវបានបន្ថយ។

### 4.5 Inference

- បណ្តាញបញ្ចេញ **98 ប្រអប់** (`7×7×2`) ក្នុងមួយរូបភាព។
- ត្រូវធ្វើ threshold លើ confidence។
- NMS ជួយលុបប្រអប់ស្ទួន; ក្រដាសរាយការណ៍ថា NMS បន្ថែម 2–3% mAP។

### 4.6 គុណវិបត្តិរបស់ YOLOv1

1. **Spatial constraint** — cell មួយទស្សន៍ទាយបានតែ ២ ប្រអប់ និង class តែមួយ ដូច្នេះវត្ថុតូចៗជាប់គ្នាច្រើន (ឧ. ហ្វូងសត្វស្លាប) ពិបាករក។
2. **Small objects** — ពិបាករកវត្ថុតូច ព្រោះ feature map coarse។
3. **Localization error** — ប្រអប់មិនត្រឹមត្រូវជាង classifier-based detector ខ្លះ។
4. **Aspect ratio ថ្មី** — ពិបាក generalize ទៅវត្ថុដែលមានសមាមាត្រមិនធម្មតា។
5. **Loss** — sum-squared error មិន align ល្អជាមួយ mAP។

> 📌 ទោះមានគុណវិបត្តិទាំងនេះ YOLOv1 បានបង្ហាញថា **single network, single pass** អាចធ្វើ detection បានលឿន និងទូទៅបានល្អ។ នេះជាមូលដ្ឋានសម្រាប់ការវិវត្តន៍បន្តបន្ទាប់។

---

## 5. ការវិវត្តន៍នៃ YOLO (History)

### 5.1 តារាងសង្ខេប

| Version | ឆ្នាំ | អ្នកបង្កើត/អង្គភាព | ចំណុចសំខាន់ | ប្រភេទ Head |
|---|---|---|---|---|
| **YOLOv1** | 2015/2016 | Joseph Redmon et al. | Single network, 7×7 grid, 24 conv + 2 FC | Grid regression |
| **YOLOv2 / YOLO9000** | 2016/2017 | Joseph Redmon, Ali Farhadi | Darknet-19, BatchNorm, **anchor boxes**, multi-scale training, 9000 classes | Anchor-based |
| **YOLOv3** | 2018 | Joseph Redmon, Ali Farhadi | Darknet-53, residual, **3 scales**, logistic classifiers | Anchor-based |
| **YOLOv4** | 2020 | Alexey Bochkovskiy et al. | CSPDarknet53, SPP, PANet, Mish, CIoU, Mosaic | Anchor-based |
| **YOLOv5** | 2020 | Ultralytics | PyTorch implementation, CSP + PANet, deployment-friendly | Anchor-based |
| **YOLOv6** | 2022 | Meituan | Anchor-free, decoupled head, re-parameterizable backbone | Anchor-free |
| **YOLOv7** | 2022 | WongKinYiu et al. | E-ELAN, auxiliary head, model scaling | Anchor-based |
| **YOLOv8** | 2023 | Ultralytics | **Anchor-free decoupled head**, C2f, TAL, DFL, multi-task | Anchor-free |
| **YOLOv9** | 2024 | Chien-Yao Wang et al. | PGI, GELAN | Anchor-free |
| **YOLOv10** | 2024 | Tsinghua University | **NMS-free** consistent dual assignments, efficiency design | Anchor-free, dual |
| **YOLO11** | 2024 | Ultralytics | C3k2, C2PSA, improved backbone/neck | Anchor-free |
| **YOLO12** | 2025 | Yunjie Tian et al. | **Attention-centric** real-time detector | Anchor-free |
| **YOLO26** | 2026 | Ultralytics | **Dual head, NMS-free option, DFL-free**, MuSGD, STAL | Anchor-free, dual |
| **YOLO27** | 2027? (preview) | Ultralytics | CNN N/S + query-based M/L, planned | Hybrid |

> ⚠️ **សំខាន់៖** តារាងនេះគ្រាន់តែជាសង្ខេប។ សមាសភាគជាក់លាក់ (ឧ. C3k2, DFL, anchor) **មិនអាចអនុវត្តគ្រប់ version** បានទេ។ ពេលសរសេររបាយការណ៍ ត្រូវនិយាយថា «នៅក្នុង YOLO26...» មិនមែន «YOLO ទូទៅមាន...» នោះទេ។

### 5.2 យុគសម័យនីមួយៗ

#### យុគសម័យទី ១ — ចាប់ផ្តើម (2015–2018)

- **YOLOv1** បង្ហាញថា detection អាចធ្វើជា regression តែមួយ។
- **YOLOv2** បន្ថែម **anchor boxes** (ពី k-means) និង BatchNorm ធ្វើឱ្យភាពជាក់លាក់កើនឡើងខ្លាំង។
- **YOLOv3** បន្ថែម **multi-scale prediction** (3 scales) និង residual connections ដើម្បីរកវត្ថុតូចបានល្អជាង។

#### យុគសម័យទី ២ — ការកែលម្អ architecture (2020–2022)

- **YOLOv4** រួមបញ្ចូលបច្ចេកទេសជាច្រើន៖ CSPDarknet53, SPP, PANet, Mish, CIoU, Mosaic augmentation។
- **YOLOv5** ធ្វើឱ្យ YOLO ងាយប្រើជាងមុនជាមួយ PyTorch និង ecosystem សម្រាប់ deployment។
- **YOLOv6** និង **YOLOv7** ស្វែងរក **efficiency** និង **re-parameterization** សម្រាប់ឧស្សាហកម្ម។

#### យុគសម័យទី ៣ — Anchor-free និង Multi-task (2023–2024)

- **YOLOv8** ផ្លាស់ទៅ **anchor-free decoupled head**, ប្រើ **TAL** និង **DFL**, និងគាំទ្រ detection, segmentation, classification, pose, OBB។
- **YOLOv9** បន្ថែម **PGI** និង **GELAN** ដើម្បីកុំឱ្យបាត់ព័ត៌មានក្នុងបណ្តាញជ្រៅ។
- **YOLOv10** ដោះស្រាយបញ្ហា NMS ដោយ **consistent dual assignments** និងបង្កើន efficiency។
- **YOLO11** ណែនាំ **C3k2** និង **C2PSA** សម្រាប់ feature extraction ល្អជាង។

#### យុគសម័យទី ៤ — Attention និង End-to-End (2025–2026)

- **YOLO12** នាំ **attention** ចូល YOLO ដោយរក្សាល្បឿន real-time។
- **YOLO26** ផ្តោតលើ **end-to-end simplicity**៖ dual head សម្រាប់ NMS-free inference, ដក DFL ចេញ, និង training recipe ថ្មី (MuSGD, Progressive Loss, STAL)។
- **YOLO27** (preview) គ្រោងប្រើ **CNN សម្រាប់ N/S** និង **query-based transformer សម្រាប់ M/L**។

### 5.3 ដ្យាក្រាមការវិវត្តន៍

```mermaid
flowchart LR
    V1["YOLOv1<br/>2015"] --> V2["YOLOv2<br/>2016"]
    V2 --> V3["YOLOv3<br/>2018"]
    V3 --> V4["YOLOv4<br/>2020"]
    V4 --> V5["YOLOv5<br/>2020"]
    V5 --> V6["YOLOv6<br/>2022"]
    V6 --> V7["YOLOv7<br/>2022"]
    V7 --> V8["YOLOv8<br/>2023"]
    V8 --> V9["YOLOv9<br/>2024"]
    V9 --> V10["YOLOv10<br/>2024"]
    V10 --> V11["YOLO11<br/>2024"]
    V11 --> V12["YOLO12<br/>2025"]
    V12 --> V26["YOLO26<br/>2026"]
    V26 --> V27["YOLO27<br/>preview"]
```

> 📌 **ចំណាំអំពីឈ្មោះ៖** YOLOv1–v12 ប្រើ «v» (ឧ. YOLOv8) ខណៈ Ultralytics ហៅជំនាន់ថ្មីថា **YOLO11**, **YOLO12**, **YOLO26** ដោយគ្មាន «v»។ ឈ្មោះ «26» មិនមែនជាលំដាប់ 13, 14, … នោះទេ ដូច្នេះកុំច្រឡំថា YOLO26 គឺ «YOLOv26» ធម្មតា។

---

## 6. YOLO Architecture ទូទៅ

### 6.1 សរុប ៥ ដំណាក់កាល

```mermaid
flowchart LR
    I["1. Input<br/>រូបភាព + preprocessing"] --> B["2. Backbone<br/>ស្រង់លក្ខណៈ"]
    B --> N["3. Neck<br/>រួមបញ្ចូលលក្ខណៈ"]
    N --> H["4. Head<br/>ទស្សន៍ទាយ box/class/mask"]
    H --> P["5. Post-process<br/>decode + NMS"]
    P --> O["Output<br/>detections"]
```

| សមាសភាគ | តួនាទី | ឧទាហរណ៍ក្នុង YOLO |
|---|---|---|
| **Input** | រៀបចំរូបភាពឱ្យស្តង់ដារ | resize/letterbox, normalize, augment |
| **Backbone** | ស្រង់លក្ខណៈពី pixel | Darknet, CSPDarknet, C3k2, C2PSA |
| **Neck** | រួមបញ្ចូលលក្ខណៈពីច្រើនកម្រិត | FPN, PAN, SPPF |
| **Head** | បញ្ចេញ prediction | Detect, Segment, Pose, OBB |
| **Post-process** | បំប្លែង output ទៅ detection | decode, threshold, NMS |

> ⚠️ **ការបែងចែកនេះជាការយល់ដឹងទូទៅ**។ YOLOv1 មិនមាន «Neck» ដាច់ដោយឡែកទេ — វាភ្ជាប់ conv layers ដោយផ្ទាល់ទៅ FC layers។ ពាក្យ Backbone/Neck/Head បានក្លាយជាទូទៅតាំងពី YOLOv4/v5 មក។

### 6.2 ដ្យាក្រាមសមាសភាគ (YOLO26)

```mermaid
flowchart TD
    subgraph INPUT["Input"]
        I["640×640×3<br/>letterbox + normalize"]
    end

    subgraph BACKBONE["Backbone"]
        C1["Conv k3 s2<br/>P1/2"]
        C2["Conv k3 s2<br/>P2/4"]
        C3["C3k2"]
        C4["Conv k3 s2<br/>P3/8"]
        C5["C3k2"]
        C6["Conv k3 s2<br/>P4/16"]
        C7["C3k2"]
        C8["Conv k3 s2<br/>P5/32"]
        C9["C3k2"]
        SPPF["SPPF"]
        PSA["C2PSA"]
    end

    subgraph NECK["Neck (FPN + PAN)"]
        U1["Upsample + Concat(P4)"]
        N1["C3k2"]
        U2["Upsample + Concat(P3)"]
        N2["C3k2 → P3 out"]
        D1["Conv s2 + Concat(P4)"]
        N3["C3k2 → P4 out"]
        D2["Conv s2 + Concat(P5)"]
        N4["C3k2 → P5 out"]
    end

    subgraph HEAD["Head"]
        DET["Detect / Segment26<br/>P3, P4, P5"]
    end

    I --> C1 --> C2 --> C3 --> C4 --> C5 --> C6 --> C7 --> C8 --> C9 --> SPPF --> PSA
    PSA --> U1 --> N1 --> U2 --> N2
    N2 --> D1 --> N3 --> D2 --> N4
    N2 --> DET
    N3 --> DET
    N4 --> DET
    C7 -.-> U1
    C5 -.-> U2
    PSA -.-> D2
```

> 📌 បន្ទាត់ចំនុច (dotted) តំណាងឱ្យ **skip connection** ពី backbone ទៅ neck។ នេះជាគំនិតរបស់ FPN៖ យក feature ពីកម្រិតផ្សេងៗមកបញ្ចូលគ្នា។

---

## 7. Input — ការរៀបចំរូបភាព

### 7.1 តួនាទីរបស់ Input

Model ទាំងអស់រំពឹង input ដែលមានទំហំ និងទម្រង់ជាក់លាក់។ ដំណាក់កាល Input មានតួនាទី៖

1. អានរូបភាពពី file, វីដេអូ ឬ webcam។
2. បំប្លែង BGR → RGB (បើចាំបាច់)។
3. **Resize** ឬ **letterbox** ទៅទំហំកំណត់ (ឧ. 640×640)។
4. **Normalize** pixel ទៅ `0–1` ឬតាម mean/std។
5. រៀបចំជា **batch tensor**។
6. ពេល training៖ បន្ថែម **data augmentation**។

### 7.2 Letterbox — ការរក្សាសមាមាត្រ

បើយើង resize រូបភាពពី `1280×720` ទៅ `640×640` ដោយផ្ទាល់ វត្ថុនឹងខូចសមាមាត្រ (stretched)។ **Letterbox** ដោះស្រាយដោយ៖

1. គណនា scale តូចបំផុតដែលធ្វើឱ្យរូបភាពទាំងមូលចូលក្នុង 640×640៖

```text
scale = min(640 / W, 640 / H)
new_W = round(W × scale)
new_H = round(H × scale)
```

2. Resize ទៅ `new_W × new_H`។
3. បន្ថែម **padding** (ជាទូទៅពណ៌ប្រផេះ `114`) ដើម្បីបំពេញ 640×640។

**ឧទាហរណ៍ជាមួយ webcam 1280×720៖**

```text
scale = min(640/1280, 640/720) = min(0.5, 0.888...) = 0.5
new_W = 640
new_H = 360
padding = (640 − 360) = 280 → 140 ខាងលើ + 140 ខាងក្រោម
```

ដូច្នេះរូបភាពពិតមានទំហំ `640×360` ហើយត្រូវបំពេញដោយ padding។

```mermaid
flowchart LR
    A["1280×720<br/>BGR frame"] --> B["Letterbox<br/>scale 0.5"]
    B --> C["640×360<br/>+ padding 140 top/bottom"]
    C --> D["640×640×3<br/>normalize"]
    D --> E["Tensor (1,3,640,640)"]
```

> ⚠️ **ផលប៉ះពាល់៖** បន្ទាប់ពី letterbox វត្ថុក្នុងរូបភាពកាន់តែតូច (ពាក់កណ្តាល)។ នេះជាហេតុផលមួយដែលវត្ថុតូចពិបាករក។ បើត្រូវការវត្ថុតូចច្បាស់ជាង អាចបង្កើន `imgsz` (ឧ. 1280) ប៉ុន្តែវាយឺតជាង។

### 7.3 ការបំប្លែង BGR → RGB

- OpenCV អានជា **BGR**។
- Model (PyTorch/Ultralytics) រំពឹង **RGB**។
- បើបំប្លែងខុស ពណ៌នឹងផ្លាស់ (ក្រហម ↔ ខៀវ) ហើយភាពជាក់លាក់ធ្លាក់ចុះ។

Ultralytics `predict()` ធ្វើការបំប្លែងនេះដោយស្វ័យប្រវត្តិ ដូច្នេះអ្នកមិនចាំបាច់ `cv2.cvtColor` មុនពេលហៅ `model.predict(frame)` ទេ។

### 7.4 Normalization

ជាទូទៅ៖

```text
pixel_norm = pixel / 255.0
```

បន្ទាប់មក model អាចធ្វើ normalization បន្ថែមតាម mean/std របស់ខ្លួន។ ការធ្វើឱ្យតម្លៃស្ថិតក្នុងជួរតូច ជួយឱ្យ training មានស្ថិរភាព។

### 7.5 Data Augmentation (ពេល Training)

ដើម្បីកុំឱ្យ model overfit និងធ្វើឱ្យវាទូទៅបានល្អ YOLO ប្រើ augmentation ដូចជា៖

| Augmentation | អ្វីដែលវាធ្វើ | ហេតុអ្វី |
|---|---|---|
| **Mosaic** | ផ្សំរូបភាព ៤ សន្លឹកជាមួយគ្នា | បង្កើនវត្ថុតូច និង context |
| **HSV** | ផ្លាស់ hue/saturation/value | បង្កើនភាពធន់នឹងពន្លឺ/ពណ៌ |
| **Horizontal Flip** | ត្រឡប់ឆ្វេង-ស្តាំ | បង្កើនទិន្នន័យ |
| **Random Scale/Translate** | ពង្រីក/ផ្លាស់ទី | រៀនទំហំ/ទីតាំងផ្សេងៗ |
| **MixUp** | លាយរូបភាពពីរ | Regularization |

> 📌 ពេល **inference** (ដូចកូដរបស់យើង) augmentation ទាំងនេះ **មិនត្រូវបានប្រើ** ទេ។ យើងគ្រាន់តែ letterbox + normalize ប៉ុណ្ណោះ។

### 7.6 ទំហំ Input និងល្បឿន

| `imgsz` | អត្ថប្រយោជន៍ | គុណវិបត្តិ |
|---|---|---|
| 320 | លឿនបំផុត | វត្ថុតូចបាត់ |
| 640 (default) | តុល្យភាពល្អ | ស្តង់ដារ |
| 1280 | វត្ថុតូចច្បាស់ | យឺត, ប្រើ memory ច្រើន |

ក្នុងកូដ `model.predict(source=frame, conf=0.5, verbose=False)` **មិនបានកំណត់ `imgsz`** ទេ ដូច្នេះវាប្រើ default `640`។

## 8. Backbone — ការស្រង់លក្ខណៈ

### 8.1 Backbone ធ្វើអ្វី?

**Backbone (បណ្តាញស្រង់យកលក្ខណៈពិសេស)** គឺជាផ្នែកដំបូងនៃ YOLO ដែលមានតួនាទីស្រង់យកលក្ខណៈសំខាន់ៗពីរូបភាព ដូចជា **គែម (edges)**, **រូបរាង (shapes)**, **វាយនភាព (textures)** និង **លក្ខណៈពិសេសផ្សេងៗ**។

វាដូចជា «ភ្នែក» របស់ model៖ មុននឹងទស្សន៍ទាយថាមានវត្ថុអ្វី និងនៅឯណា វាត្រូវយល់ថារូបភាពមានលក្ខណៈអ្វីខ្លះជាមុនសិន។

### 8.2 សមាសភាគមូលដ្ឋាន

| សមាសភាគ | តួនាទី | ការពន្យល់សាមញ្ញ |
|---|---|---|
| **Conv (Convolution)** | ស្រង់លក្ខណៈ | រអិល kernel លើរូបភាព |
| **BatchNorm (BN)** | ធ្វើឱ្យ training ស្ថិរភាព | ធ្វើ normalize តម្លៃក្នុង layer |
| **Activation (SiLU)** | បន្ថែម non-linearity | ជួយឱ្យ model រៀនរូបរាងស្មុគស្មាញ |
| **Residual / Skip Connection** | រក្សាព័ត៌មានពី layer មុន | កាត់បន្ថយបញ្ហា gradient បាត់ |
| **CSP / C2f / C3k2** | រៀបចំ block ប្រកបដោយ efficiency | បែងចែក channel និងភ្ជាប់ឡើងវិញ |
| **SPPF** | បង្កើន receptive field ដោយថោក | max pooling ច្រើនកម្រិត |
| **C2PSA** | បន្ថែម attention | មើលផ្នែកសំខាន់នៃ feature |

> 📌 YOLOv1 ប្រើ **Leaky ReLU** និង dropout។ YOLOv5 ឡើងទៅប្រើ **SiLU** និង BatchNorm ជាទូទៅ។ ការផ្លាស់ប្តូរតូចៗបែបនេះជា **version-specific**។

### 8.3 ហេតុអ្វីត្រូវការបណ្តាញជ្រៅ?

1. **លក្ខណៈជាក់លាក់ → លក្ខណៈអរូបី**៖ layer ដំបូងឃើញគែម/ពណ៌; layer ជ្រៅឃើញវត្ថុទាំងមូល។
2. **Receptive field ធំ**៖ ដើម្បីយល់វត្ថុធំ និង context។
3. **Downsampling**៖ បន្ថយទំហំ feature map ដើម្បីលឿន និងសន្សំ memory។

ប៉ុន្តែបណ្តាញជ្រៅពេកអាចបាត់ព័ត៌មានលម្អិត (information bottleneck)។ នេះជាហេតុផលដែល YOLO ប្រើ **skip connections**, **CSP** និង **multi-scale features**។

### 8.4 ប្រភេទ Block សំខាន់ៗ

#### Conv Block

```text
Conv2d → BatchNorm → SiLU
```

នេះជា «ឥដ្ឋ» មូលដ្ឋានបំផុត។

#### Residual Block

```text
x → Conv → Conv → + x → output
```

ការបូក `x` ត្រឡប់ចូល (skip connection) ជួយឱ្យ gradient ហូរបានល្អ និងរក្សាព័ត៌មានដើម។

#### CSP (Cross Stage Partial)

CSP បែងចែក feature ជាពីរផ្នែក៖ ផ្នែកមួយឆ្លងកាត់ block ច្រើន ផ្នែកមួយទៀតឆ្លងកាត់ផ្ទាល់ បន្ទាប់មកភ្ជាប់គ្នា។ វាជួយបន្ថយការគណនា និងបង្កើន gradient flow។

#### C3k2 (YOLO11 ឡើងទៅ)

`C3k2` គឺជា block បែប CSP ដែល Ultralytics ប្រើក្នុង YOLO11 និង YOLO26 ជំនួស `C2f` របស់ YOLOv8។ វារក្សា **gradient flow** និងអនុញ្ញាតឱ្យកំណត់ kernel size តាម block ខាងក្នុង ដើម្បីសម្រួល efficiency។

#### SPPF (Spatial Pyramid Pooling — Fast)

SPPF យក feature map មកឆ្លងកាត់ **max pooling 5×5 បីដងជាប់គ្នា** បន្ទាប់មក **concatenate** លទ្ធផលទាំងអស់។

```text
x → MaxPool5 → MaxPool5 → MaxPool5 → Concat(x, p1, p2, p3)
```

អត្ថប្រយោជន៍៖ បង្កើន **receptive field** និងរកឃើញវត្ថុធំៗ ដោយមិនចាំបាច់បន្ថែម parameter ច្រើន។

#### C2PSA (YOLO11 ឡើងទៅ)

`C2PSA` បន្ថែម **Position-Sensitive Attention** ចូល block។ វាជួយ model ផ្តោតលើតំបន់សំខាន់ និងយល់ context ទូលំទូលាយជាងមុន។

> ⚠️ C2PSA មិនមានក្នុង YOLOv8 ឬ YOLOv1 ទេ។ កុំសរសេរថា «YOLO ទូទៅប្រើ C2PSA»។

### 8.5 Backbone របស់ YOLO26s (ឧទាហរណ៍ជាក់ស្តែង)

តារាងខាងក្រោមផ្អែកលើ `yolo26.yaml` និង width scale `0.50` របស់ `s`។ ចំនួន channel ត្រូវបានបង្ហាញប្រហែលតាមការគណនា scale។

| Layer | Module | Output size (input 640) | Channels (s) | តួនាទី |
|---|---|---|---|---|
| 0 | Conv k3 s2 | 320×320 | 32 | បន្ថយទំហំ ½ |
| 1 | Conv k3 s2 | 160×160 | 64 | បន្ថយទំហំ ¼ |
| 2 | C3k2 | 160×160 | 128 | ស្រង់លក្ខណៈ P2 |
| 3 | Conv k3 s2 | 80×80 | 128 | P3/8 |
| 4 | C3k2 | 80×80 | 256 | លក្ខណៈវត្ថុតូច |
| 5 | Conv k3 s2 | 40×40 | 256 | P4/16 |
| 6 | C3k2 | 40×40 | 256 | លក្ខណៈវត្ថុមធ្យម |
| 7 | Conv k3 s2 | 20×20 | 512 | P5/32 |
| 8 | C3k2 | 20×20 | 512 | លក្ខណៈវត្ថុធំ |
| 9 | SPPF | 20×20 | 512 | បង្កើន receptive field |
| 10 | C2PSA | 20×20 | 512 | Attention |

> 📌 ក្នុង YAML ពិត លេខ layer អាចខុសគ្នាតាម version និង scale។ តារាងនេះគឺសម្រាប់ឱ្យអ្នកយល់ **លំដាប់ និងតួនាទី** ប៉ុណ្ណោះ។

### 8.6 Model Scaling (n / s / m / l / x)

YOLO ប្រើ **compound scaling** ដើម្បីបង្កើត model ច្រើនទំហំពី architecture តែមួយ៖

| Scale | អត្ថន័យ | ប្រើសម្រាប់ |
|---|---|---|
| **n (nano)** | តូចបំផុត, លឿនបំផុត | Edge device, mobile, CPU |
| **s (small)** | តូច | Real-time លើ GPU មធ្យម |
| **m (medium)** | មធ្យម | តុល្យភាព |
| **l (large)** | ធំ | ភាពជាក់លាក់ខ្ពស់ |
| **x (extra-large)** | ធំបំផុត | Server/GPU ខ្លាំង |

ការកើន scale បង្កើនទាំង **depth** (ចំនួន layer) និង **width** (ចំនួន channel)។ នេះធ្វើឱ្យ parameter និង FLOPs កើនឡើង។

**ឧទាហរណ៍ YOLO26 detection (COCO)៖**

| Model | Params (M) | FLOPs (B) | mAP50-95 |
|---|---|---|---|
| YOLO26n | 2.4 | 5.5 | 40.9 |
| YOLO26s | 9.5 | 20.9 | 48.6 |
| YOLO26m | 20.4 | 68.4 | 53.1 |
| YOLO26l | 24.8 | 86.8 | 55.0 |
| YOLO26x | 55.7 | 194.4 | 57.5 |

> 📌 តួលេខទាំងនេះមកពី Ultralytics Docs (YOLO26)។ វាអាចខុសគ្នាបន្តិចតាម package version និងវិធីវាស់។

### 8.7 ភាពខុសគ្នាតាម Version

| Version | Backbone សំខាន់ |
|---|---|
| YOLOv1 | 24 conv layers (GoogLeNet-inspired) |
| YOLOv2 | Darknet-19 |
| YOLOv3 | Darknet-53 + residual |
| YOLOv4 | CSPDarknet53 |
| YOLOv5 | CSPDarknet (C3) |
| YOLOv8 | CSP-style + C2f |
| YOLO11 / YOLO26 | C3k2 + SPPF + C2PSA |
| YOLO27 (planned M/L) | UltraViT (attention) |

---

## 9. Neck — ការរួមបញ្ចូលលក្ខណៈ

### 9.1 បញ្ហាដែល Neck ដោះស្រាយ

Backbone ផ្តល់ feature ច្រើនកម្រិត៖

- **P3 (80×80)**៖ លម្អិតខ្ពស់ ប៉ុន្តែ semantic ទាប (ដឹងគែម/ពណ៌ តែមិនយល់វត្ថុច្បាស់)។
- **P5 (20×20)**៖ semantic ខ្ពស់ (យល់វត្ថុ/context) ប៉ុន្តែ resolution ទាប (បាត់វត្ថុតូច)។

ដូច្នេះយើងត្រូវការ **រួមបញ្ចូល** ទាំងពីរ៖ យក **semantic** ពី P5 មកបញ្ចូលជាមួយ **resolution** ពី P3។

**Neck (ផ្នែករួមបញ្ចូលលក្ខណៈ)** រួមបញ្ចូលលក្ខណៈពីកម្រិតផ្សេងៗ ដើម្បីឱ្យ head មានទាំងព័ត៌មានលម្អិត និងអត្ថន័យ។

### 9.2 FPN — Top-Down Pathway

**FPN (Feature Pyramid Network)** បញ្ជូន semantic ពីកម្រិតជ្រៅ (P5) ទៅកម្រិតរាក់ (P3)៖

```mermaid
flowchart TD
    P5["P5<br/>20×20<br/>semantic ខ្ពស់"] --> U1["Upsample ×2"]
    U1 --> C1["Concat ជាមួយ P4"]
    P4["P4<br/>40×40"] --> C1
    C1 --> N4["P4' 40×40"]
    N4 --> U2["Upsample ×2"]
    U2 --> C2["Concat ជាមួយ P3"]
    P3["P3<br/>80×80<br/>resolution ខ្ពស់"] --> C2
    C2 --> N3["P3' 80×80"]
```

នេះជា **top-down**៖ ព័ត៌មាន semantic ធ្វើដំណើរចុះមករក resolution ខ្ពស់។

### 9.3 PAN — Bottom-Up Pathway

បន្ទាប់ពី FPN, **PAN (Path Aggregation Network)** បញ្ជូន localization ពីកម្រិតរាក់ (P3) ត្រឡប់ឡើងទៅកម្រិតជ្រៅ (P5)៖

```text
P3' → Conv stride 2 → Concat ជាមួយ P4' → P4''
P4'' → Conv stride 2 → Concat ជាមួយ P5 → P5'
```

នេះជា **bottom-up**៖ ព័ត៌មាន localization ធ្វើដំណើរឡើងទៅកម្រិត semantic។

### 9.4 FPN + PAN រួមគ្នា

```mermaid
flowchart LR
    subgraph TOPDOWN["FPN — Top-down"]
        A["P5"] --> B["Upsample"]
        B --> C["+ P4"]
        C --> D["P4'"]
        D --> E["Upsample"]
        E --> F["+ P3"]
        F --> G["P3'"]
    end
    subgraph BOTTOMUP["PAN — Bottom-up"]
        G --> H["Downsample"]
        H --> I["+ P4'"]
        I --> J["P4''"]
        J --> K["Downsample"]
        K --> L["+ P5"]
        L --> M["P5'"]
    end
```

លទ្ធផលគឺ feature បីកម្រិតដែលមានទាំង **semantic** និង **localization**៖

- **P3'** (80×80) — វត្ថុតូច
- **P4''** (40×40) — វត្ថុមធ្យម
- **P5'** (20×20) — វត្ថុធំ

### 9.5 ហេតុអ្វីប្រើ Concat មិនមែន Add?

| វិធី | អ្វីដែលវាធ្វើ | អត្ថប្រយោជន៍ |
|---|---|---|
| **Concat** | ភ្ជាប់ channel ពី feature ពីរ | រក្សាព័ត៌មានទាំងពីរ |
| **Add** | បូកតម្លៃ channel តាម channel | សន្សំ channel តែអាចបាត់ព័ត៌មាន |

YOLO ប្រើ **Concat** ក្នុង neck ដើម្បីរក្សាលក្ខណៈពីទាំងសងខាង។ បន្ទាប់មក `C3k2` កែច្នៃ feature ដែលបានបញ្ចូល។

### 9.6 Neck របស់ YOLO26s

| ជំហាន | ប្រតិបត្តិការ | ទំហំ | Channel (s) |
|---|---|---|---|
| 1 | Upsample P5 + Concat P4 | 40×40 | 768 (concat) |
| 2 | C3k2 | 40×40 | 256 |
| 3 | Upsample + Concat P3 | 80×80 | 512 (concat) |
| 4 | C3k2 → P3 output | 80×80 | 128 |
| 5 | Conv s2 + Concat P4' | 40×40 | 384 (concat) |
| 6 | C3k2 → P4 output | 40×40 | 256 |
| 7 | Conv s2 + Concat P5 | 20×20 | 768 (concat) |
| 8 | C3k2 → P5 output | 20×20 | 512 |

> 📌 លំដាប់នេះត្រូវនឹង YAML របស់ `yolo26.yaml`៖ `Upsample → Concat → C3k2 → Upsample → Concat → C3k2 → Conv s2 → Concat → C3k2 → Conv s2 → Concat → C3k2`។

### 9.7 ភាពខុសគ្នាតាម Version

| Version | Neck |
|---|---|
| YOLOv3 | FPN-like multi-scale (គ្មាន PAN ពេញលេញ) |
| YOLOv4 / v5 | SPP + PANet |
| YOLOv8 | PAN-FPN ជាមួយ C2f |
| YOLO11 | PAN-FPN ជាមួយ C3k2 |
| YOLO26 | PAN-FPN + attention layer បន្ថែមមួយក្នុង neck |
| YOLO27 (M/L planned) | FPN/PAN ជាមួយ UltraViT backbone |

> ⚠️ ក្រដាស YOLO26 រាយការណ៍ថា ការបន្ថែម **attention layer មួយ** ក្នុង detection neck ជួយបង្កើនភាពជាក់លាក់ ដោយល្បឿនស្ទើរតែមិនផ្លាស់ប្តូរ។ នេះជា **ចំណុចជាក់លាក់របស់ YOLO26**។

---

## 10. Head — ការទស្សន៍ទាយ

### 10.1 Head ធ្វើអ្វី?

**Head (ក្បាលបណ្តាញ)** ទទួល feature ពី neck ហើយបញ្ចេញ **prediction** ជាក់ស្តែង៖

- សម្រាប់ detection៖ box + class + score
- សម្រាប់ segmentation៖ box + class + mask
- សម្រាប់ pose៖ box + keypoints
- សម្រាប់ OBB៖ rotated box + angle

### 10.2 Dense Prediction

YOLO ជា **dense detector**៖ វាទស្សន៍ទាយនៅ **គ្រប់ទីតាំង** នៃ feature map មិនមែនតែតំបន់ដែលបានជ្រើស (proposal) នោះទេ។

ឧទាហរណ៍ P3 មាន `80×80 = 6,400` ទីតាំង។ នៅទីតាំងនីមួយៗ head បញ្ចេញ class scores និង box offsets។

### 10.3 Anchor-based Head (YOLOv2–v7)

- កំណត់ anchor boxes ជាមុន (ឧ. 3 anchors ក្នុងមួយកម្រិត)។
- ទស្សន៍ទាយ `tx, ty, tw, th` ជា offset ពី anchor។
- ត្រូវការ decode ជាមួយ anchor width/height។

### 10.4 Anchor-free Head (YOLOv8 ឡើងទៅ)

- មិនប្រើ anchor boxes។
- នៅចំណុចមួយ (grid cell center) ទស្សន៍ទាយ **ចម្ងាយទៅ ៤ ជ្រុង** នៃប្រអប់៖ `left, top, right, bottom`។
- ងាយស្រួលជាង និងមាន parameter តិចជាង។

### 10.5 Decoupled Head

**Decoupled head** បែងចែក branch សម្រាប់ classification និង box regression ដោយឡែកពីគ្នា៖

```mermaid
flowchart TD
    F["Feature ពី Neck"] --> C["Classification Branch<br/>Conv → Conv → cls logits"]
    F --> B["Box Branch<br/>Conv → Conv → box"]
    F --> M["Mask Branch<br/>(segmentation only)"]
```

ហេតុអ្វី? ព្រោះ classification និង localization ត្រូវការលក្ខណៈខុសគ្នា។ ការបែងចែក branch ជួយឱ្យការរៀនមានប្រសិទ្ធភាពជាង head រួមមួយ។

### 10.6 Objectness Score

នៅ YOLOv3–v5 head បញ្ចេញ **objectness** ដែលបង្ហាញថា «តើមានវត្ថុនៅទីនេះឬអត់»។ ពិន្ទុចុងក្រោយគឺ៖

```text
score = objectness × class_probability
```

ចាប់ពី **YOLOv8** មក YOLO លុប objectness ចេញ ហើយទស្សន៍ទាយ class probability ដោយផ្ទាល់ (anchor-free, BCE)។ ដូច្នេះកុំយល់ច្រឡំថា YOLO គ្រប់ version មាន objectness។

### 10.7 DFL (Distribution Focal Loss)

YOLOv8 ដល់ YOLO11 ប្រើ **DFL** សម្រាប់ box regression៖ ជំនួសការទស្សន៍ទាយលេខ ១ សម្រាប់ជ្រុងមួយ វាទស្សន៍ទាយ **distribution លើ K bins** (ជាទូទៅ `K=16`) ហើយគណនាតម្លៃរំពឹងទុក៖

```text
d = Σ i × softmax(z)_i ,  i = 0..K−1
```

អត្ថប្រយោជន៍៖ រៀន distribution បានល្អជាងលេខតែមួយ។
គុណវិបត្តិ៖ parameter កើន ៤ ដង (K bins × 4 sides) និងមាន **range កំណត់** `(K−1) × stride` pixels។

**YOLO26 ដក DFL ចេញទាំងស្រុង** ហើយប្រើ direct regression ជាមួយ L1 loss។ នេះធ្វើឱ្យ head ស្រាលជាង និងមាន range គ្មានកំណត់។

### 10.8 Dual Head ក្នុង YOLO26

YOLO26 មាន head ពីរ៖

| Head | តួនាទី | NMS? | លក្ខណៈ |
|---|---|---|---|
| **One-to-many** | Dense prediction សម្រាប់ training | ត្រូវការ NMS | ភាពជាក់លាក់ខ្ពស់ជាងបន្តិច |
| **One-to-one** | ចំណុចមួយក្នុងមួយវត្ថុ | មិនត្រូវការ | NMS-free, deployment សាមញ្ញ |

តាម Ultralytics Docs៖ `model.predict()` ធម្មតាប្រើ **one-to-many + NMS** ដើម្បីភាពជាក់លាក់។ បើចង់បាន NMS-free ត្រូវបញ្ជាក់ `nms=False`។

> 📌 នេះជាចំណុចសំខាន់សម្រាប់របាយការណ៍៖ **YOLO26 គាំទ្រ NMS-free ប៉ុន្តែមិនមែនជា default គ្រប់ផ្លូវទេ**។ កូដរបស់យើងមិនបានកំណត់ `nms=False` ដូច្នេះវាប្រើផ្លូវ default (NMS)។

### 10.9 ទំហំ Output និងការគណនា 8400

សម្រាប់ detection នៅ input 640×640 និង 80 classes៖

```text
P3: 80 × 80 = 6,400
P4: 40 × 40 = 1,600
P5: 20 × 20 =   400
Total = 8,400 ទីតាំង
```

នៅទីតាំងនីមួយៗ head បញ្ចេញ៖

```text
4 (box) + 80 (classes) = 84 លេខ
```

ដូច្នេះ tensor output (one-to-many) មានទំហំ៖

```text
(1, 84, 8400)
```

បើជា segmentation ក៏មានបន្ថែម៖

```text
mask coefficients: 32 លេខ ក្នុងមួយ detection
prototype masks: 32 × 160 × 160 (ធម្មតា នៅ input 640)
```

> 📌 ចំនួន `32` គឺជា **mask dimension** ដែល Ultralytics ប្រើ (32 prototypes / 32 coefficients)។ មិនត្រូវច្រឡំជាមួយ 32 classes ទេ។

### 10.10 ប្រភេទ Head តាម Task

| Task | Head | Output |
|---|---|---|
| Detection | `Detect` | box + class |
| Instance Segmentation | `Segment` / `Segment26` | box + class + mask coefficients + prototypes |
| Pose | `Pose` | box + keypoints |
| OBB | `OBB` | rotated box + angle |
| Classification | `Classify` | class logits |

### 10.11 ភាពខុសគ្នាតាម Version

| Version | Head |
|---|---|
| YOLOv1 | 2 FC layers → 7×7×30 |
| YOLOv2–v3 | Anchor-based, multi-scale |
| YOLOv4–v7 | Anchor-based, decoupled ខ្លះ |
| YOLOv8 | Anchor-free, decoupled, DFL, TAL |
| YOLOv9/v10 | Anchor-free, efficiency/NMS-free |
| YOLO11 | Anchor-free, decoupled, C3k2 |
| YOLO26 | Anchor-free, **dual head, DFL-free** |

---

## 11. ដំណើរការទិន្នន័យពេញលេញ (Data Flow)

ផ្នែកនេះភ្ជាប់គ្រប់សមាសភាគចូលគ្នា ដោយប្រើឧទាហរណ៍ webcam `1280×720` និង model `yolo26s-seg`។

### 11.1 ជំហានទី ១ — អាន Frame

```text
cap.read() → frame ទំហំ 1280×720×3 (BGR)
```

### 11.2 ជំហានទី ២ — Preprocess

```text
letterbox → 640×640
BGR → RGB
normalize → 0–1
tensor → (1, 3, 640, 640)
```

### 11.3 ជំហានទី ៣ — Backbone

```text
640×640×3
→ P1 320×320
→ P2 160×160
→ P3 80×80
→ P4 40×40
→ P5 20×20
→ SPPF + C2PSA
```

### 11.4 ជំហានទី ៤ — Neck

```text
P5 → upsample → concat P4 → C3k2 → 40×40
→ upsample → concat P3 → C3k2 → 80×80 (P3 out)
→ downsample → concat P4 → C3k2 → 40×40 (P4 out)
→ downsample → concat P5 → C3k2 → 20×20 (P5 out)
```

### 11.5 ជំហានទី ៥ — Head

```text
Detect/Segment head ទទួល [P3 out, P4 out, P5 out]
→ box logits
→ class logits
→ mask coefficients (seg)
→ prototype masks (seg)
```

### 11.6 ជំហានទី ៦ — Decode

```text
box distances (ltrb) → xyxy
class logits → probabilities
mask coefficients + prototypes → masks
```

### 11.7 ជំហានទី ៧ — Filter និង NMS

```text
confidence < 0.5 → លុប
NMS (IoU threshold ~0.7) → លុបប្រអប់ស្ទួន
max_det → កំណត់ចំនួនអតិបរមា
```

### 11.8 ជំហានទី ៨ — Scale Back

ប្រអប់ដែលបានពី 640×640 ត្រូវបំប្លែងត្រឡប់ទៅទំហំដើម `1280×720`៖

```text
x_original = (x_640 − pad_x) / scale
y_original = (y_640 − pad_y) / scale
```

### 11.9 ជំហានទី ៩ — បង្ហាញលទ្ធផល

`results[0].plot()` គូរប្រអប់, mask, ឈ្មោះថ្នាក់ និង confidence លើ frame ដើម។

```mermaid
sequenceDiagram
    participant Cam as Webcam
    participant CV as OpenCV
    participant M as YOLO26s-seg
    participant PP as Post-process
    participant UI as អេក្រង់

    Cam->>CV: frame 1280×720 (BGR)
    CV->>M: letterbox 640×640 + normalize
    M->>M: Backbone → Neck → Head
    M->>PP: boxes / classes / coefficients / prototypes
    PP->>PP: decode + conf 0.5 + NMS
    PP->>UI: annotated frame
    UI->>Cam: រង់ចាំ frame បន្ទាប់
```

### 11.10 តារាងសង្ខេបទិន្នន័យ

| ដំណាក់កាល | Tensor / ទម្រង់ | ចំណាំ |
|---|---|---|
| Input | `1×3×640×640` | float32, normalized |
| P3 | `1×C×80×80` | វត្ថុតូច |
| P4 | `1×C×40×40` | វត្ថុមធ្យម |
| P5 | `1×C×20×20` | វត្ថុធំ |
| Detect output | `1×84×8400` | 80 classes |
| Prototypes | `1×32×160×160` | seg (ធម្មតា នៅ 640) |
| Mask coeffs | `1×32×8400` | seg |
| Final | `N` detections | បន្ទាប់ពី NMS |

> ⚠️ លំដាប់ជាក់ស្តែងអាចខុសគ្នាបន្តិចតាម implementation (ឧ. ការធ្វើ NMS មុន/ក្រោយ mask assembly)។ គំនិតសំខាន់គឺ **Input → Backbone → Neck → Head → Post-process**។

---

## 12. Feature Extraction លម្អិត

### 12.1 តើ «Feature» ជាអ្វី?

**Feature** គឺជាលក្ខណៈដែល model រៀនដកស្រង់ចេញពីរូបភាព។ ឧទាហរណ៍៖

- Layer ដំបូង៖ គែម (edges), ពណ៌ (colors), ការផ្លាស់ប្តូរពន្លឺ។
- Layer កណ្តាល៖ វាយនភាព (textures), ជ្រុង (corners), រូបរាងសាមញ្ញ។
- Layer ជ្រៅ៖ ផ្នែកវត្ថុ (parts), វត្ថុទាំងមូល, context។

### 12.2 ហេតុអ្វី Feature កាន់តែអរូបី?

បណ្តាញជ្រៅបញ្ចូលព័ត៌មានពី receptive field ធំឡើងៗ។ ដូច្នេះ neuron មួយនៅ layer ជ្រៅ «ឃើញ» តំបន់ធំ ហើយអាចឆ្លើយតបនឹងរូបរាងវត្ថុទាំងមូល ជាជាង pixel តែមួយ។

**ឧទាហរណ៍ Receptive Field៖**

- Conv `3×3` មួយ → RF `3×3`
- Conv `3×3` ពីរ → RF `5×5`
- Conv `3×3` បី → RF `7×7`
- បើមាន stride 2 នៅកណ្តាល → RF កើនលឿនជាង

### 12.3 លក្ខណៈនៅកម្រិតនីមួយៗ

| កម្រិត | Stride | ទំហំ 640 | លក្ខណៈ | វត្ថុដែលសមស្រប |
|---|---|---|---|---|
| P1 | 2 | 320×320 | គែម, ពណ៌ | លម្អិតតូចបំផុត |
| P2 | 4 | 160×160 | វាយនភាព | វត្ថុតូច |
| P3 | 8 | 80×80 | ផ្នែកវត្ថុ | វត្ថុតូច-មធ្យម |
| P4 | 16 | 40×40 | វត្ថុ | វត្ថុមធ្យម |
| P5 | 32 | 20×20 | context | វត្ថុធំ |

> 📌 YOLO ជាទូទៅប្រើ **P3, P4, P5** សម្រាប់ detection។ ការបន្ថែម P2 (ដូច `yolo26-p2.yaml`) ជួយវត្ថុតូចខ្លាំង ប៉ុន្តែយឺតជាង និងប្រើ memory ច្រើន។

### 12.4 តើ SPPF ជួយដល់ Feature Extraction យ៉ាងដូចម្តេច?

SPPF ប្រើ max pooling ដដែលៗ ដើម្បីបង្កើត feature ដែលមាន receptive field ធំជាង។ វាជួយឱ្យ head យល់ context នៃវត្ថុធំៗ និងធ្វើឱ្យ detection មានស្ថិរភាព។ វាថោកជាងការបន្ថែម conv layers ច្រើន។

### 12.5 តើ Attention ជួយដល់ Feature Extraction យ៉ាងដូចម្តេច?

**Attention** ជួយ model ផ្តោតលើតំបន់សំខាន់ និងភ្ជាប់ព័ត៌មានពីចម្ងាយ (long-range context)។

- `C2PSA` ក្នុង YOLO11/YOLO26 បន្ថែម attention ក្នុង backbone។
- YOLO12 ប្រើ attention ច្រើនជាងមុន (attention-centric)។
- YOLO27 M/L (planned) ប្រើ **UltraViT** ដែលមាន self-attention ក្នុង stage ជ្រៅបំផុត។

> ⚠️ Attention មិនមែនជាសមាសភាគចាំបាច់របស់ YOLO គ្រប់ version ទេ។ YOLOv1–v7 ជា CNN សុទ្ធ។

### 12.6 ការគណនា FLOPs (ឧទាហរណ៍)

សម្រាប់ conv `3×3`, input `80×80×64`, output `80×80×128`៖

```text
FLOPs ≈ H × W × K × K × C_in × C_out
      = 80 × 80 × 3 × 3 × 64 × 128
      ≈ 471,859,200
      ≈ 0.47 GFLOPs
```

នេះពន្យល់ថាហេតុអ្វី **resolution ខ្ពស់** និង **channel ច្រើន** ធ្វើឱ្យ model យឺត។

### 12.7 តារាងសង្ខេប

| គំនិត | តួនាទី | ឧបករណ៍ក្នុង YOLO |
|---|---|---|
| Convolution | ស្រង់លក្ខណៈមូលដ្ឋាន | Conv layers |
| Downsampling | បន្ថយទំហំ | stride 2 |
| Residual | រក្សាព័ត៌មាន | skip connections |
| CSP | សន្សំការគណនា | C3, C2f, C3k2 |
| Multi-scale pooling | បង្កើន receptive field | SPPF |
| Attention | ផ្តោតលើតំបន់សំខាន់ | C2PSA, UltraViT |

---

## 13. Feature Fusion

### 13.1 បញ្ហា៖ Semantic vs Resolution

| កម្រិត | Semantic | Resolution | បញ្ហា |
|---|---|---|---|
| P3 | ទាប | ខ្ពស់ | ដឹងលម្អិត តែមិនយល់វត្ថុ |
| P5 | ខ្ពស់ | ទាប | យល់វត្ថុ តែបាត់វត្ថុតូច |

**Feature fusion** ដោះស្រាយដោយយកព័ត៌មានពីទាំងពីរមកបញ្ចូលគ្នា។

### 13.2 FPN និង PAN

| វិធី | ទិសដៅ | អ្វីដែលបាន |
|---|---|---|
| **FPN** | ពីកម្រិតជ្រៅ → រាក់ (top-down) | semantic ទៅ resolution ខ្ពស់ |
| **PAN** | ពីកម្រិតរាក់ → ជ្រៅ (bottom-up) | localization ទៅ semantic ខ្ពស់ |

ការរួមគ្នាផ្តល់ feature ដែល «យល់» ទាំងអត្ថន័យ និងទីតាំង។

### 13.3 ដ្យាក្រាម FPN + PAN

```mermaid
flowchart TD
    P5["P5<br/>20×20<br/>semantic ខ្ពស់"] --> UP1["Upsample 2×"]
    UP1 --> CAT1["Concat"]
    P4["P4<br/>40×40"] --> CAT1
    CAT1 --> C3K2_1["C3k2"]
    C3K2_1 --> P4OUT["P4' 40×40"]
    P4OUT --> UP2["Upsample 2×"]
    UP2 --> CAT2["Concat"]
    P3["P3<br/>80×80"] --> CAT2
    CAT2 --> C3K2_2["C3k2"]
    C3K2_2 --> P3OUT["P3' 80×80"]
    P3OUT --> DOWN1["Conv stride 2"]
    DOWN1 --> CAT3["Concat"]
    P4OUT --> CAT3
    CAT3 --> C3K2_3["C3k2"]
    C3K2_3 --> P4OUT2["P4'' 40×40"]
    P4OUT2 --> DOWN2["Conv stride 2"]
    DOWN2 --> CAT4["Concat"]
    P5 --> CAT4
    CAT4 --> C3K2_4["C3k2"]
    C3K2_4 --> P5OUT["P5' 20×20"]
```

### 13.4 ហេតុអ្វីការរួមបញ្ចូលជួយវត្ថុតូច?

វត្ថុតូចមាន pixel តិច។ បើយើងប្រើតែ P5 (20×20) វត្ថុតូចអាចបាត់ទាំងស្រុង។ ប៉ុន្តែ P3 (80×80) នៅមានព័ត៌មានលម្អិត។ ដោយយក semantic ពី P5 មកបញ្ចូល P3 យើងទទួលបាន feature ដែលអាចរកវត្ថុតូចបានល្អជាង។

### 13.5 ឧទាហរណ៍ជាក់ស្តែង

ស្រមៃថាអ្នកមើលរូបថតពីលើអាកាស៖

- រថយន្តនៅចម្ងាយឆ្ងាយមានទំហំតូចណាស់ (ប៉ុន្មាន pixel)។
- P5 អាចដឹងថា «មានផ្លូវ» ប៉ុន្តែមិនឃើញរថយន្តតូច។
- P3 ឃើញចំណុចតូចៗ ប៉ុន្តែមិនដឹងថាជារថយន្ត។
- FPN/PAN រួមបញ្ចូលព័ត៌មានទាំងពីរ → រករថយន្តតូចបាន។

### 13.6 តារាងប្រៀបធៀបវិធី Fusion

| វិធី | លក្ខណៈ | ប្រើក្នុង |
|---|---|---|
| **FPN** | Top-down, សាមញ្ញ | YOLOv3, RetinaNet |
| **PANet** | FPN + bottom-up | YOLOv4, v5 |
| **PAN-FPN** | ទាំងពីរ, concat | YOLOv8, YOLO11, YOLO26 |
| **BiFPN** | Weighted fusion | EfficientDet (មិនមែន YOLO ស្តង់ដារ) |
| **Transformer fusion** | Attention-based | DETR, YOLO27 M/L (planned) |

> 📌 YOLO26 បន្ថែម **attention layer មួយ** ក្នុង neck ដើម្បីជួយ fusion។ នេះជាការកែលម្អតូច ប៉ុន្តែជា **version-specific**។

---

## 14. Bounding Box Prediction

### 14.1 ប្រអប់ត្រូវបានទស្សន៍ទាយយ៉ាងដូចម្តេច?

មានវិធីសំខាន់បី៖

1. **Direct regression** (YOLOv1, YOLO26)
2. **Anchor-based offset** (YOLOv2–v7)
3. **Anchor-free distance** (YOLOv8+)

### 14.2 YOLOv1 — Direct Regression

ក្នុង cell មួយ បណ្តាញទស្សន៍ទាយ៖

```text
x, y  = ចំណុចកណ្តាល ទាក់ទងនឹង cell (0–1)
w, h  = ទទឹង/កម្ពស់ ទាក់ទងនឹងរូបភាព (0–1)
```

ការប្រើ `sqrt(w)` និង `sqrt(h)` ក្នុង loss ជួយកុំឱ្យប្រអប់ធំមានឥទ្ធិពលខ្លាំងពេក។

### 14.3 Anchor-based Decode

សម្រាប់ anchor ដែលមានទំហំ `(pw, ph)` និងចំណុចកណ្តាល `(cx, cy)`៖

```text
bx = sigmoid(tx) + cx
by = sigmoid(ty) + cy
bw = pw × exp(tw)
bh = ph × exp(th)
```

បន្ទាប់មកគុណនឹង stride ដើម្បីបាន pixel។

### 14.4 Anchor-free Decode (YOLOv8+)

នៅចំណុច `(cx, cy)` បណ្តាញទស្សន៍ទាយចម្ងាយ ៤៖

```text
left, top, right, bottom
```

ប្រអប់គឺ៖

```text
x1 = cx − left
y1 = cy − top
x2 = cx + right
y2 = cy + bottom
```

**ឧទាហរណ៍៖** ចំណុចកណ្តាល `(320, 320)` និង `(left, top, right, bottom) = (10, 20, 15, 25)`៖

```text
x1 = 320 − 10 = 310
y1 = 320 − 20 = 300
x2 = 320 + 15 = 335
y2 = 320 + 25 = 345
```

ប្រអប់ = `(310, 300, 335, 345)`។

### 14.5 DFL និង Range

DFL ទស្សន៍ទាយ distribution លើ `K` bins សម្រាប់ជ្រុងមួយ។ តម្លៃអតិបរមាគឺ `(K−1) × stride` pixels។

ឧទាហរណ៍ `K=16`, `stride=32`៖

```text
max distance = 15 × 32 = 480 pixels
max width ≈ 2 × 480 = 960 pixels
```

បើវត្ថុធំជាងនេះ (ឧ. រូបភាព 1280) ប្រអប់អាចមិនគ្រប់។ នេះជាហេតុផលមួយដែល YOLO26 ដក DFL ចេញ។

### 14.6 YOLO26 — Direct Regression

YOLO26 កំណត់ `reg_max = 1` ហើយប្រើ **L1 loss** លើ direct box coordinates។ នេះផ្តល់៖

- Head ស្រាលជាង (parameter តិច)
- Range គ្មានកំណត់
- Export ងាយជាង
- ត្រូវការ training recipe ដើម្បីរក្សាភាពជាក់លាក់ (Progressive Loss, STAL)

### 14.7 Box Loss

| Loss | ប្រើក្នុង | គំនិត |
|---|---|---|
| **MSE / Sum-squared** | YOLOv1 | ងាយតែមិន align ជាមួយ IoU |
| **GIoU** | ជំនាន់ក្រោយ | ដោះស្រាយករណីមិនត្រួតគ្នា |
| **CIoU** | YOLOv4/v5 | បន្ថែម aspect ratio |
| **DFL** | YOLOv8–v11 | Distribution លើ bins |
| **L1** | YOLO26 | Direct regression |

### 14.8 ការអាន Box ក្នុងកូដ

```python
r = results[0]

# ប្រអប់ជា xyxy (pixel)
xyxy = r.boxes.xyxy

# ប្រអប់ជា xywh (center)
xywh = r.boxes.xywh

# ពិន្ទុជឿជាក់
conf = r.boxes.conf

# class id
cls = r.boxes.cls

# ឈ្មោះ class
names = [r.names[int(c)] for c in cls]
```

### 14.9 តារាងសង្ខេប

| Version | វិធីទស្សន៍ទាយ Box | ត្រូវការ Anchor? |
|---|---|---|
| YOLOv1 | Direct x,y,w,h | ទេ |
| YOLOv2–v7 | Offset ពី anchor | បាទ |
| YOLOv8–YOLO11 | Distance ពីចំណុច | ទេ |
| YOLO26 | Direct regression | ទេ |
| YOLO27 M/L (planned) | Query-based decoder | ទេ |

---

## 15. Class Prediction

### 15.1 តើ Class Prediction ជាអ្វី?

បន្ទាប់ពីដឹងថា «មានវត្ថុនៅទីនេះ» model ត្រូវដឹងថា «វត្ថុនេះជាអ្វី»។ នេះជា **classification**។

សម្រាប់ COCO dataset មាន **80 classes** ដូចជា `person`, `bicycle`, `car`, `dog`, `cat`, …

### 15.2 Logits, Softmax និង Sigmoid

- **Logits** = លេខដើមដែល model បញ្ចេញ (មិនទាន់ normalize)។
- **Softmax** = បំប្លែង logits ទៅ probability ដែល **បូកគ្នាបាន 1**។ ប្រើពេល class មានតែមួយ (mutually exclusive)។
- **Sigmoid** = បំប្លែង logit នីមួយៗទៅ `0–1` ដោយឯករាជ្យ។ ប្រើពេលវត្ថុអាចមានច្រើន class ក្នុងពេលតែមួយ (multi-label)។

| វិធី | លក្ខណៈ | ប្រើក្នុង |
|---|---|---|
| Softmax | class បូកគ្នា = 1 | YOLOv1, v2 |
| Sigmoid + BCE | ឯករាជ្យ, multi-label | YOLOv3 ឡើងទៅ |

### 15.3 Objectness និង Class Score

| Version | រូបមន្តពិន្ទុ |
|---|---|
| YOLOv1 | `Pr(Class) × IoU` |
| YOLOv3–v5 | `objectness × class_prob` |
| YOLOv8+ | `class_prob` ដោយផ្ទាល់ (គ្មាន objectness) |
| YOLO26 | ដូច YOLOv8+ |

> 📌 ការលុប objectness ធ្វើឱ្យ head សាមញ្ញជាង ប៉ុន្តែអាចផ្លាស់ប្តូរអត្ថន័យនៃ «confidence»។ ត្រូវពន្យល់ឱ្យបានត្រឹមត្រូវតាម version។

### 15.4 ឧទាហរណ៍ការគណនា

ស្រមៃថា model បញ្ចេញ class logits សម្រាប់វត្ថុមួយ៖

```text
person: 4.2
dog:    1.1
car:   -0.5
```

បើប្រើ softmax៖

```text
P(person) ≈ 0.95
P(dog)    ≈ 0.04
P(car)    ≈ 0.01
```

បើប្រើ sigmoid លើ logit `person = 4.2`៖

```text
P(person) = 1 / (1 + e^(−4.2)) ≈ 0.985
```

តម្លៃខុសគ្នាព្រោះវិធី normalize ខុសគ្នា។

### 15.5 Class Imbalance

ក្នុង dataset ពិត វត្ថុខ្លះមានច្រើន ខ្លះមានតិច។ ឧទាហរណ៍ `person` អាចមានរាប់ពាន់ ខណៈ `toaster` មានតែប៉ុន្មាន។ Model អាចរៀន class ច្រើនបានល្អ តែ class តិចបាត់។

ដំណោះស្រាយ៖

- បន្ថែមទិន្នន័យ class តិច
- Class weighting
- Focal loss (សម្រាប់ imbalance)
- Data augmentation

### 15.6 ការកំណត់ចំនួន Class ផ្ទាល់ខ្លួន

បើអ្នក train លើ dataset ផ្ទាល់ខ្លួន ចំនួន class អាចតិចជាង 80។ ឧទាហរណ៍ ៣ classes (cat, dog, person)៖

```yaml
nc: 3
names: ["cat", "dog", "person"]
```

Head នឹងបញ្ចេញ `4 + 3 = 7` channels ក្នុងមួយទីតាំង ជំនួស 84។

### 15.7 តារាងសង្ខេប

| សំណួរ | ចម្លើយ |
|---|---|
| ចំនួន class ស្តង់ដារ COCO? | 80 |
| Activation ទំនើប? | Sigmoid (BCE) |
| តើ objectness នៅមាន? | ទេ ចាប់ពី YOLOv8 |
| តើអាច multi-label បានទេ? | បាទ (sigmoid ឯករាជ្យ) |

---

## 16. Confidence Score

### 16.1 និយមន័យតាម Version

| Version | អត្ថន័យ Confidence |
|---|---|
| YOLOv1 | `Pr(Object) × IoU(pred, truth)` |
| YOLOv3–v5 | Objectness (ប្រូបាប៊ីលីតេមានវត្ថុ) × class prob |
| YOLOv8+ | Class probability ដែលបានពី sigmoid |
| YOLO26 | ដូច YOLOv8+ |

> ⚠️ ដោយសារអត្ថន័យផ្លាស់ប្តូរ ការប្រៀបធៀប «confidence 0.5» រវាង version ផ្សេងគ្នាមិនត្រឹមត្រូវ 100% ទេ។

### 16.2 រូបមន្ត YOLOv1

```text
Confidence = Pr(Object) × IoU(pred, truth)
```

- បើគ្មានវត្ថុ → `Pr(Object) = 0` → confidence = 0។
- បើមានវត្ថុ → confidence ស្មើនឹង IoU រវាងប្រអប់ទស្សន៍ទាយ និងប្រអប់ពិត។

### 16.3 ការប្រើ Threshold

ក្នុងកូដ៖

```python
results = model.predict(source=frame, conf=0.5, verbose=False)
```

 `conf=0.5` មានន័យថា **លុប detection ដែលមានពិន្ទុទាបជាង 0.5**។

| Threshold | លទ្ធផល |
|---|---|
| ទាប (0.1) | រកឃើញច្រើន ប៉ុន្តែ false positive ច្រើន |
| មធ្យម (0.25–0.5) | តុល្យភាព |
| ខ្ពស់ (0.8) | ជឿជាក់ខ្ពស់ ប៉ុន្តែបាត់វត្ថុ (false negative) |

> 📌 Ultralytics `predict()` default គឺ `conf=0.25`។ កូដរបស់យើងកំណត់ `0.5` ដូច្នេះវាតឹងជាង default។

### 16.4 Confidence មិនមែន Accuracy

Confidence ខ្ពស់ **មិនមានន័យថា** ត្រូវ 100% ទេ។ វាគ្រាន់តែជាការប៉ាន់ស្មានរបស់ model។ Model អាច «ជឿជាក់ខ្លាំង» តែខុស (overconfident) ឬ «ជឿជាក់តិច» តែត្រូវ។

**Calibration** គឺជាដំណើរការធ្វើឱ្យ confidence ត្រូវនឹងភាពជាក់ស្តែង។ វាសំខាន់ក្នុងកម្មវិធីដូចជា វេជ្ជសាស្ត្រ ឬរថយន្តស្វយ័ត។

### 16.5 ឧទាហរណ៍ជាក់ស្តែង

ស្រមៃថាអ្នកឈរនៅមុខ webcam៖

- Model ឃើញ «person» ជាមួយ confidence `0.92` → បង្ហាញ។
- Model ឃើញ «chair» ជាមួយ confidence `0.31` → បើ `conf=0.5` វាលុបចោល។
- បើអ្នកបន្ថយ `conf=0.2` វានឹងបង្ហាញ «chair» ប៉ុន្តែអាចភាន់ច្រើនជាង។

### 16.6 តារាងសង្ខេប

| ពាក្យ | អត្ថន័យ |
|---|---|
| Confidence | ពិន្ទុជឿជាក់របស់ detection |
| Threshold | កម្រិតកាត់ |
| Precision | ភាពត្រឹមត្រូវនៃអ្វីដែលរកឃើញ |
| Recall | សមត្ថភាពរកឃើញវត្ថុទាំងអស់ |
| Calibration | ភាពស៊ីសង្វាក់រវាង confidence និងភាពពិត |

---

## 17. Non-Maximum Suppression (NMS)

### 17.1 ហេតុអ្វីត្រូវការ NMS?

YOLO ទស្សន៍ទាយនៅគ្រប់ទីតាំង។ វត្ថុតែមួយអាចទទួលបានប្រអប់ច្រើនពី cell ជាប់គ្នា ឬពី scale ផ្សេងគ្នា។

```text
person: 0.91 (box A)
person: 0.88 (box B, ត្រួតគ្នាខ្លាំង)
person: 0.72 (box C, ត្រួតគ្នាខ្លាំង)
```

បើមិនលុប អ្នកនឹងឃើញ «person ៣ នាក់» ទោះមានតែម្នាក់។

### 17.2 ជំហាន NMS

1. តម្រៀបប្រអប់តាម **score** ចុះ។
2. ជ្រើសប្រអប់ដែលមាន score ខ្ពស់បំផុត → រក្សាទុក។
3. គណនា **IoU** រវាងប្រអប់នោះ និងប្រអប់ដែលនៅសល់។
4. បើ `IoU > threshold` → លុបប្រអប់នោះចោល។
5. ធ្វើម្តងទៀតជាមួយប្រអប់ដែលនៅសល់។

```mermaid
flowchart TD
    A["ប្រអប់ + ពិន្ទុ"] --> B["តម្រៀបតាម score"]
    B --> C["ជ្រើសប្រអប់ខ្ពស់បំផុត"]
    C --> D["រក្សាទុក"]
    C --> E{"IoU លើស threshold?"}
    E -->|បាទ| F["លុបប្រអប់ស្ទួន"]
    E -->|ទេ| G["រក្សាទុក"]
    F --> H{"នៅសល់?"}
    G --> H
    H -->|បាទ| C
    H -->|ទេ| I["លទ្ធផលចុងក្រោយ"]
```

### 17.3 Pseudo-code

```python
def nms(boxes, scores, iou_threshold=0.7):
    # boxes: list of (x1, y1, x2, y2)
    # scores: list of confidence
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    keep = []

    while order:
        i = order.pop(0)
        keep.append(i)

        remaining = []
        for j in order:
            if iou(boxes[i], boxes[j]) <= iou_threshold:
                remaining.append(j)
        order = remaining

    return keep
```

### 17.4 Class-wise NMS vs Agnostic NMS

| ប្រភេទ | អ្វីដែលវាធ្វើ | ពេលប្រើ |
|---|---|---|
| **Class-wise** | NMS ដោយឡែកតាម class | ធម្មតា (default) |
| **Agnostic** | NMS ឆ្លងកាត់គ្រប់ class | ពេល class មិនសំខាន់ |

ឧទាហរណ៍៖ ប្រអប់ «person» និង «dog» ត្រួតគ្នា។ Class-wise NMS រក្សាទាំងពីរ (ព្រោះ class ខុសគ្នា)។ Agnostic NMS អាចលុបមួយក្នុងចំណោមពួកវា។

### 17.5 Soft-NMS និង WBF

- **Soft-NMS**៖ ជំនួសការលុបចោល វាបន្ថយ score ប្រអប់ដែលត្រួតគ្នា។ អាចជួយវត្ថុជាប់គ្នា។
- **WBF (Weighted Box Fusion)**៖ រួមបញ្ចូលប្រអប់ច្រើនជាប្រអប់តែមួយ ដោយថ្លឹងតាម score។ ប្រើពេល ensemble។

YOLO ស្តង់ដារប្រើ NMS ធម្មតា។

### 17.6 បញ្ហារបស់ NMS

1. **យឺត** — ត្រូវគណនា IoU ច្រើនដង ជាពិសេសពេលមានប្រអប់ច្រើន។
2. **ពិបាក export** — NMS ជា operation ក្រៅបណ្តាញ; engine ខ្លះមិនគាំទ្រ។
3. **Hyperparameter** — ត្រូវកំណត់ `iou` threshold តាមកម្មវិធី។
4. **វត្ថុជាប់គ្នា** — អាចលុបវត្ថុពិតបើត្រួតគ្នាខ្លាំង។

### 17.7 NMS-free

- **YOLOv10** បង្ហាញ **consistent dual assignments** ដើម្បី train head ដែលមិនត្រូវការ NMS។
- **YOLO26** មាន **one-to-one head** ដែលផ្តល់ prediction តែមួយក្នុងមួយវត្ថុ → មិនត្រូវការ NMS។

ប៉ុន្តែក្នុងការប្រើប្រាស់ធម្មតា YOLO26 នៅតែប្រើ NMS លើ one-to-many head ដើម្បីភាពជាក់លាក់។ ដូច្នេះ **NMS មិនទាន់បាត់ទាំងស្រុងទេ**។

### 17.8 NMS ក្នុង Segmentation

សម្រាប់ instance segmentation៖

1. ធ្វើ NMS លើ **boxes** ដើម្បីលុប detection ស្ទួន។
2. បន្ទាប់មកបង្កើត **mask** សម្រាប់ detection ដែលនៅសល់។

ដូច្នេះ mask មិនចាំបាច់ NMS ដោយឡែកទេ ព្រោះវាភ្ជាប់នឹង box។

### 17.9 តារាងសង្ខេប

| ពាក្យ | អត្ថន័យ |
|---|---|
| NMS | លុបប្រអប់ស្ទួន |
| IoU threshold | កម្រិតត្រួតគ្នាដែលចាត់ថាស្ទួន |
| Class-wise | NMS តាម class |
| Agnostic | NMS ឆ្លង class |
| NMS-free | មិនត្រូវការ NMS (one-to-one head) |

## 18. Object Detection vs Image Segmentation

### 18.1 ភាពខុសគ្នាមូលដ្ឋាន

| ការងារ | អ្វីដែលវាបញ្ចេញ | ឧទាហរណ៍ |
|---|---|---|
| **Image Classification** | ថ្នាក់តែមួយសម្រាប់រូបភាពទាំងមូល | «រូបនេះជាឆ្កែ» |
| **Object Detection** | ប្រអប់ + ថ្នាក់ + ពិន្ទុ | «ឆ្កែនៅទីនេះ (box)» |
| **Semantic Segmentation** | ថ្នាក់សម្រាប់គ្រប់ pixel | «pixel ទាំងអស់នេះជាឆ្កែ» |
| **Instance Segmentation** | mask ដាច់ដោយឡែកសម្រាប់វត្ថុនីមួយៗ | «ឆ្កែ ២ ក្បាល → mask ២» |

```mermaid
flowchart LR
    subgraph DET["Object Detection"]
        D1["Bounding Box"] --> D2["class + score"]
    end
    subgraph SEM["Semantic Segmentation"]
        S1["គ្រប់ pixel"] --> S2["class map"]
    end
    subgraph INS["Instance Segmentation"]
        I1["វត្ថុនីមួយៗ"] --> I2["mask + box + class"]
    end
```

### 18.2 ឧទាហរណ៍ជាក់ស្តែង

ស្រមៃថាមានកៅអីពីរនៅក្នុងរូបភាព៖

- **Detection**៖ ប្រអប់ ២ ជុំវិញកៅអីទាំងពីរ ជាមួយ label «chair» និង confidence។
- **Semantic segmentation**៖ pixel ទាំងអស់ដែលជាកៅអីត្រូវបានដាក់ពណ៌ដូចគ្នា — មិនខ្វល់ថាកៅអីមួយណា។
- **Instance segmentation**៖ កៅអីទី ១ មាន mask ពណ៌មួយ កៅអីទី ២ មាន mask ពណ៌មួយទៀត — បែងចែកបានថាជាវត្ថុពីរផ្សេងគ្នា។

### 18.3 YOLO ធ្វើ Segmentation យ៉ាងដូចម្តេច?

YOLO segmentation មិនមែនជា «model ថ្មីទាំងស្រុង» ទេ។ វាប្រើ **backbone និង neck ដូចគ្នា** ប៉ុន្តែបន្ថែម **segmentation head**។

#### Prototype-based Segmentation

1. Backbone + neck ផលិត feature។
2. Head ផលិត **prototype masks** ចំនួន `K` (ឧ. 32) សម្រាប់រូបភាពទាំងមូល។
3. សម្រាប់ detection នីមួយៗ head ផលិត **mask coefficients** ចំនួន `K`។
4. Mask របស់វត្ថុត្រូវបានគណនាជា **linear combination**៖

```text
Mask_i = sigmoid( Σ_k c_{i,k} × P_k )
```

ដែល `P_k` ជា prototype ទី k និង `c_{i,k}` ជា coefficient របស់វត្ថុ i។

5. Mask ត្រូវបាន **crop** តាមប្រអប់ និង upsample ទៅទំហំដើម។

```mermaid
flowchart TD
    F["Feature ពី Neck"] --> P["Prototype Module<br/>32 prototypes"]
    F --> C["Mask Coefficients<br/>32 ក្នុងមួយវត្ថុ"]
    P --> M["Linear Combination"]
    C --> M
    M --> S["Sigmoid"]
    S --> CR["Crop តាម Box"]
    CR --> UP["Upsample ទៅទំហំដើម"]
    UP --> OUT["Instance Mask"]
```

> 📌 វិធីនេះថោកជាងការទស្សន៍ទាយ mask ពេញទំហំសម្រាប់វត្ថុនីមួយៗ ព្រោះ prototype ត្រូវបានគណនាតែម្តង។ វាជាគំនិតដូច YOLACT។

### 18.4 YOLO26 កែលម្អ Segmentation យ៉ាងដូចម្តេច?

ក្រដាស YOLO26 រាយការណ៍ការកែលម្អពីរ៖

1. **Multi-Scale Proto Module**៖ ជំនួសការបង្កើត prototype ពី feature កម្រិតខ្ពស់តែមួយ វាប្រើ feature ច្រើនកម្រិត (multi-scale) មកបញ្ចូលគ្នា។ នេះផ្តល់ semantic ល្អជាង និង mask គុណភាពខ្ពស់ជាង។
2. **Auxiliary Semantic Segmentation Loss**៖ បន្ថែម branch បណ្តោះអាសន្នដែលរៀន semantic mask ក្នុងពេល training។ វាត្រូវបាន **ដកចេញពេល inference** ដូច្នេះមិនបន្ថែមការគណនាទេ។

លទ្ធផលដែលរាយការណ៍៖ ការកើនឡើងរហូតដល់ **+3.7 mask AP** បើធៀបនឹង YOLO11។

### 18.5 Metrics សម្រាប់ Segmentation

| Metric | អត្ថន័យ |
|---|---|
| **Box mAP** | គុណភាពប្រអប់ |
| **Mask mAP** | គុណភាព mask |
| **Mask IoU** | ភាពត្រួតគ្នារវាង mask ទស្សន៍ទាយ និង mask ពិត |
| **mIoU** | មធ្យម IoU (សម្រាប់ semantic segmentation) |

**YOLO26s-seg (COCO)៖**

| Metric | តម្លៃ |
|---|---|
| Box mAP50-95 | 47.3 |
| Mask mAP50-95 | 40.0 |
| Params | 10.4M |
| FLOPs | 34.5B |
| CPU ONNX latency | 118.4 ms |
| T4 TensorRT latency | 3.3 ms |

> 📌 តួលេខទាំងនេះមកពី Ultralytics Docs (YOLO26 segmentation) និងជាតម្លៃ E2E។ Params/FLOPs ជាតម្លៃ **fused** បន្ទាប់ពីបញ្ចូល Conv/BN; checkpoint ពេញអាចបង្ហាញចំនួនខ្ពស់ជាង។ តម្លៃអាចខុសគ្នាតាម hardware/export។

### 18.6 ការអាន Mask ក្នុងកូដ

```python
r = results[0]

if r.masks is not None:
    masks = r.masks.data      # (N, H, W) binary masks
    xy = r.masks.xy           # polygons ជា pixel
    xyn = r.masks.xyn         # polygons normalized

    # ឧទាហរណ៍៖ ភាគរយផ្ទៃដែល mask ទី ១ គ្របដណ្តប់
    coverage = masks[0].float().mean().item()
```

> ⚠️ `masks.data` ជាទូទៅមាន resolution ទាបជាងរូបភាពដើម (ឧ. 160×160)។ បើចង់បាន mask ទំហំដើម ត្រូវប្រើ `retina_masks=True` ពេល predict។

### 18.7 តារាងប្រៀបធៀប

| លក្ខណៈ | Detection | Instance Segmentation |
|---|---|---|
| Output | Box + class | Box + class + mask |
| ចំនួនវត្ថុដូចគ្នា | ប្រអប់ដាច់ដោយឡែក | Mask ដាច់ដោយឡែក |
| ភាពលម្អិត | ប្រអប់ប៉ុណ្ណោះ | រូបរាង pixel |
| ល្បឿន | លឿនជាង | យឺតជាងបន្តិច |
| Metric | Box mAP | Box mAP + Mask mAP |
| កូដរបស់យើង | មិនមែន | ✅ (`-seg`) |

> 📌 កូដ `Lab Exercise1 Live Webcam Segmentation using YOLO.py` ប្រើ `yolo26s-seg.pt` ដូច្នេះវាធ្វើ **instance segmentation** មិនមែន semantic segmentation ទេ។ ពាក្យ «Segmentation» ក្នុងឈ្មោះ file មានន័យថា instance segmentation។

---

## 19. YOLO26 លម្អិត

### 19.1 ទីតាំង និងការចេញផ្សាយ

- **YOLO26** ជាគ្រួសារ YOLO ចេញផ្សាយដោយ **Ultralytics**។
- Ultralytics Docs រាយការណ៍ថាចេញផ្សាយក្នុង **ខែមករា 2026**។
- ក្រដាស៖ *Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models* (arXiv:2606.03748, ខែមិថុនា 2026)។
- មាន **5 scales**៖ n, s, m, l, x។
- គាំទ្រ **7 tasks**៖ detection, instance segmentation, semantic segmentation, depth, classification, pose, OBB។

### 19.2 គោលដៅរចនា ៣

1. **End-to-end simplicity** — កាត់បន្ថយ post-processing និងភាពស្មុគស្មាញពេល deploy។
2. **Deployment efficiency** — head ស្រាល, export ងាយ, លឿនលើ CPU/edge។
3. **Stronger optimization** — training recipe ថ្មីដើម្បីរក្សាភាពជាក់លាក់។

### 19.3 ចំណុចថ្មីសំខាន់ៗ

| ចំណុច | អ្វីដែលវាធ្វើ | ហេតុអ្វីសំខាន់ |
|---|---|---|
| **Dual head** | one-to-many + one-to-one | ជម្រើសរវាងភាពជាក់លាក់ និង NMS-free |
| **DFL-free** | ដក Distribution Focal Loss | head ស្រាល, range គ្មានកំណត់ |
| **MuSGD** | Muon + SGD optimizer | បង្កើន convergence |
| **Progressive Loss** | ផ្លាស់ទម្ងន់ loss ទៅ one-to-one បន្តិចម្តងៗ | align training នឹង inference |
| **STAL** | ធានា positive assignment សម្រាប់វត្ថុតូច | កាត់បន្ថយការបាត់វត្ថុតូច |
| **Multi-scale Proto** | prototype ពីច្រើនកម្រិត | mask ល្អជាង |
| **Aux semantic loss** | semantic branch ពេល training | ជួយ convergence (ដកចេញពេល inference) |
| **RLE (pose)** | uncertainty-aware keypoint | keypoint ត្រឹមត្រូវជាង |
| **Angle loss (OBB)** | ដោះស្រាយ angle ambiguity | OBB ត្រឹមត្រូវជាង |

### 19.4 Dual Head និង NMS

| ផ្លូវ | Output | NMS | ពេលប្រើ |
|---|---|---|---|
| One-to-many | `(N, nc+4, 8400)` | ត្រូវការ | Default, ភាពជាក់លាក់ |
| One-to-one | ចំនួន fixed detections | មិនត្រូវការ | Deployment លឿន |

ក្រដាស YOLO26 រាយការណ៍ថា one-to-one head ផ្តល់អតិបរមា **300 detections** ក្នុងមួយរូបភាព។ ចំនួននេះអាចខុសគ្នាតាម export/implementation។

### 19.5 DFL Removal

YOLO26 កំណត់ `reg_max = 1`។ នេះមានន័យថាមិនមាន distribution លើ 16 bins ទៀតទេ — វាទស្សន៍ទាយ box ដោយផ្ទាល់ ហើយប្រើ **L1 loss**។

អត្ថប្រយោជន៍ដែលក្រដាសរាយការណ៍៖

- កាត់បន្ថយ parameter និង FLOPs នៅ head។
- ដោះស្រាយដែនកំណត់ range សម្រាប់វត្ថុធំ។
- Export ងាយជាងលើ runtime ដែលគាំទ្រតែ operator ស្តង់ដារ។

### 19.6 Training Recipe

#### MuSGD

MuSGD រួមបញ្ចូល **Muon** និង **SGD**៖

- សម្រាប់ parameter ពហុវិមាត្រ (conv kernels, linear weights) → លាយ Muon update និង SGD update។
- សម្រាប់ parameter ១ វិមាត្រ (bias, normalization scales) → ប្រើ SGD សុទ្ធ។

គោលបំណងគឺធ្វើឱ្យ training ស្ថិរភាព និងលឿនជាងមុន។

#### Progressive Loss

```text
L_total = α(t) × L_one2many + (1 − α(t)) × L_one2one
```

ដែល `α(t)` ថយចុះពីតម្លៃដំបូងទៅតម្លៃចុងក្រោយ។ ដើម training ផ្តោតលើ one-to-many (supervision សម្បូររៀនលឿន) បន្ទាប់មកផ្លាស់ទៅ one-to-one (inference path)។

#### STAL

**STAL (Small-Target-Aware Label Assignment)** ដោះស្រាយបញ្ហាវត្ថុតូចដែលអាចមាន **positive anchor សូន្យ** បន្ទាប់ពី downsampling។

វិធី៖ ក្នុងពេលជ្រើស candidate ប៉ុណ្ណោះ បើទទឹង ឬកម្ពស់ ground-truth តូចជាង stride តូចបំផុត (`s_min = 8`) វាត្រូវបាន **clamp** ទៅ `s_ref = 16`។ ប្រអប់ដើមនៅដដែលសម្រាប់ regression។

នេះធានាថាវត្ថុតូចមាន positive assignment ហើយមិនបាត់ gradient។

### 19.7 Architecture YAML របស់ YOLO26

`yolo26.yaml` មានលក្ខណៈសំខាន់៖

```yaml
nc: 80
end2end: True
reg_max: 1

backbone:
  - [-1, 1, Conv, [64, 3, 2]]
  - [-1, 1, Conv, [128, 3, 2]]
  - [-1, 2, C3k2, [256, False, 0.25]]
  - [-1, 1, Conv, [256, 3, 2]]
  - [-1, 2, C3k2, [512, False, 0.25]]
  - [-1, 1, Conv, [512, 3, 2]]
  - [-1, 2, C3k2, [512, True]]
  - [-1, 1, Conv, [1024, 3, 2]]
  - [-1, 2, C3k2, [1024, True]]
  - [-1, 1, SPPF, [1024, 5, 3, True]]
  - [-1, 2, C2PSA, [1024]]

head:
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]]
  - [[-1, 6], 1, Concat, [1]]
  - [-1, 2, C3k2, [512, True]]
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]]
  - [[-1, 4], 1, Concat, [1]]
  - [-1, 2, C3k2, [256, True]]
  - [-1, 1, Conv, [256, 3, 2]]
  - [[-1, 13], 1, Concat, [1]]
  - [-1, 2, C3k2, [512, True]]
  - [-1, 1, Conv, [512, 3, 2]]
  - [[-1, 10], 1, Concat, [1]]
  - [-1, 1, C3k2, [1024, True, 0.5, True]]
  - [[16, 19, 22], 1, Detect, [nc]]
```

> 📌 អ្នកមិនចាំបាច់ចងចាំ YAML ទាំងនេះទេ។ គោលបំណងគឺឱ្យអ្នកឃើញថា **backbone → neck → head** ត្រូវបានកំណត់ជាលំដាប់ layer យ៉ាងដូចម្តេច។

### 19.8 YOLO26 vs YOLO11 (សង្ខេប)

| លក្ខណៈ | YOLO11 | YOLO26 |
|---|---|---|
| NMS | ត្រូវការ | ជម្រើស NMS-free |
| DFL | មាន | ដកចេញ |
| Head | One head | Dual head |
| Optimizer | SGD/AdamW | MuSGD |
| Label assignment | TAL | TAL + STAL |
| Segmentation | Proto | Multi-scale proto + aux loss |
| ការចេញផ្សាយ | 2024 | 2026 |

### 19.9 អ្វីដែល YOLO26 មិនមែន

- មិនមែនជា «model ដែលមិនចាំបាច់ train» ទេ — វានៅតែត្រូវការ dataset និង training សម្រាប់ class ថ្មី។
- មិនមែនជា «NMS បាត់ទាំងស្រុង» ទេ — one-to-many path នៅតែប្រើ NMS។
- មិនមែនជា «segmentation ដូច SAM» ទេ — YOLO26-seg ជា instance segmentation សម្រាប់ class ដែលបាន train។

---

## 20. YOLO27 — អ្វីដែលគេដឹងនៅឡើយ

### 20.1 ស្ថានភាព

| ព័ត៌មាន | ស្ថានភាព |
|---|---|
| ចេញផ្សាយ | **មិនទាន់** (preview) |
| កាលបរិច្ឆេទប៉ាន់ស្មាន | ដើមឆ្នាំ 2027 |
| Weights | មិនមាន |
| Code / package support | មិនមាន |
| Benchmarks | Preliminary (អាចផ្លាស់ប្តូរ) |

> ⚠️ **កុំសរសេរក្នុងរបាយការណ៍ថា «ខ្ញុំបាន train YOLO27»** ព្រោះមិនអាចធ្វើបាននៅឡើយ។ សរសេរថា «YOLO27 ជា preview ដែលបានប្រកាស» ហើយប្រើ YOLO26 សម្រាប់ការពិសោធន៍ជាក់ស្តែង។

### 20.2 Architecture ដែលបានគ្រោងទុក

YOLO27 មាន **ពីររចនាសម្ព័ន្ធ** ក្រោម interface តែមួយ៖

```mermaid
flowchart TD
    subgraph NS["YOLO27 N / S"]
        A["CNN Backbone<br/>dual-scale detection"] --> B["Fine map សម្រាប់វត្ថុតូច"]
        A --> C["Coarse map សម្រាប់វត្ថុធំ"]
        B --> D["NMS-free / one-to-many"]
        C --> D
    end
    subgraph ML["YOLO27 M / L"]
        E["UltraViT Backbone<br/>self-attention ក្នុង stage ជ្រៅ"] --> F["FPN / PAN Neck"]
        F --> G["Transformer Decoder<br/>object queries"]
        G --> H["NMS-free detections"]
    end
```

#### N/S — CNN និង Dual-Scale Detection

- ប្រើ **CNN architecture** ស្រាល។
- ជំនួសការទស្សន៍ទាយលើ **៣ scales** (fine, medium, coarse) ដោយទស្សន៍ទាយតែ **២ scales**៖
  - **fine map** សម្រាប់វត្ថុតូច
  - **coarse map** សម្រាប់វត្ថុធំ
- ដក medium map ចេញ → កាត់បន្ថយការគណនានៅ head។
- ពង្រីក **early high-resolution stage** ដើម្បីចាប់ព័ត៌មានលម្អិតវត្ថុតូច។

#### M/L — Query-based NMS-free

- ប្រើ **transformer decoder** ដែល refine **object queries** ចំនួនកំណត់។
- បញ្ចេញ detection ដោយផ្ទាល់ → **មិនត្រូវការ NMS**។
- ប្រើ **UltraViT backbone** ដែលមាន **self-attention** ក្នុង stage ជ្រៅបំផុត។
- បន្ទាប់មក **FPN/PAN neck** សម្រាប់ multi-scale fusion។

#### Foreground Alignment Supervision

- ក្នុង training មាន branch ស្រាលមួយរៀនបែងចែក «object» និង «background» នៅគ្រប់ទីតាំង។
- គោលបំណង៖ កាត់បន្ថយគម្លាតរវាង one-to-many (training) និង one-to-one (inference)។
- Branch នេះ **ដកចេញពេល inference/export** → គ្មានការចំណាយបន្ថែម។

### 20.3 លទ្ធផល Preliminary

| Model | mAP50-95 (640) | Latency RTX PRO 6000 (ms) | Params (M) |
|---|---|---|---|
| YOLO27n | 42.6 | 0.44 | 3.0 |
| YOLO27s | 50.1 | 0.64 | 11.8 |
| YOLO27m | 56.4 | 1.01 | 24.6 |
| YOLO27l | 60.5 | 1.86 | 72.3 |

- YOLO27l ឈានដល់ **61.4 mAP** នៅ input 800 pixels។
- ជា model ដំបូងរបស់ Ultralytics ដែលឆ្លងកាត់ **60 mAP** លើ COCO។

> ⚠️ តួលេខទាំងនេះជា **preliminary** ហើយអាចផ្លាស់ប្តូរមុនពេលចេញផ្សាយ។ កុំយកទៅប្រៀបធៀបជាស្ថាពរក្នុងរបាយការណ៍ដោយមិនបញ្ជាក់ថា «preliminary»។

### 20.4 តើវាប៉ះពាល់ដល់កូដយ៉ាងដូចម្តេច?

បើអ្នកសរសេរ៖

```python
model = YOLO("yolo27s-seg.pt")
```

វានឹង **បរាជ័យ** នៅខែធ្នូ 2026 ព្រោះ file មិនមាន។ កូដដែលរត់បានគឺ៖

```python
model = YOLO("yolo26s-seg.pt")
```

### 20.5 តារាងប្រៀបធៀប YOLO26 vs YOLO27

| លក្ខណៈ | YOLO26 | YOLO27 |
|---|---|---|
| ស្ថានភាព | ចេញផ្សាយ | Preview |
| Weights | មាន | មិនមាន |
| Scales | n/s/m/l/x | n/s/m/l |
| N/S architecture | CNN | CNN dual-scale |
| M/L architecture | CNN | Query-based + UltraViT |
| NMS-free | ជម្រើស | ស្តង់ដារសម្រាប់ M/L |
| ការប្រើក្នុងកូដ | ✅ | ❌ (មិនទាន់) |

### 20.6 របៀបនិយាយក្នុងរបាយការណ៍

ឧទាហរណ៍ប្រយោគត្រឹមត្រូវ៖

> «ឯកសារនេះផ្តោតលើ YOLO26 ដែលជា version ចេញផ្សាយចុងក្រោយ និងត្រូវបានប្រើក្នុងកូដ។ YOLO27 ត្រូវបានប្រកាសជា preview ជាមួយ architecture ពីរ (CNN សម្រាប់ N/S និង query-based សម្រាប់ M/L) ប៉ុន្តែ weights មិនទាន់មានដល់ខែធ្នូ 2026។»

ប្រយោគដែល **មិនគួរ** សរសេរ៖

> «ខ្ញុំបានរត់ YOLO27 និងទទួលបាន mAP 60.5។»

**បើលោកគ្រូទាមទារ YOLO27 ជាក់លាក់៖**

1. ពន្យល់ថា YOLO27 មិនទាន់ចេញផ្សាយ និងគ្មាន weights គិតត្រឹមខែធ្នូ 2026។
2. ប្រើ **YOLO26s-seg** ជា baseline ជាក់ស្តែង ហើយពិភាក្សា YOLO27 ជា **future work**។
3. បើត្រូវការលទ្ធផល YOLO27 ពិត ត្រូវរង់ចាំការចេញផ្សាយ ឬសាកសួរលោកគ្រូអំពី version ដែលគាត់ចង់បានឱ្យពិតប្រាកដ។

---

## 20A. Report-Ready Section — YOLO27 Architecture with YOLO26, Models and Parameters

> **ផ្នែកនេះត្រៀមសម្រាប់ចម្លងទៅរបាយការណ៍ផ្លូវការ**
>
> - **Focus សំខាន់៖** YOLO27 Architecture (តាមការទាមទាររបស់លោកគ្រូ)។
> - **Context/Released baseline៖** YOLO26 ដែលជា version ចេញផ្សាយចុងក្រោយ និងជា model ដែលកូដជាក់ស្តែងប្រើ។
> - **ផ្នែកនេះជាការបន្ថែម៖** មិនបានលុប ឬកែខ្លឹមសារចាស់នៃ README ទេ។
> - **ស្ថានភាពព័ត៌មាន៖** គិតត្រឹមថ្ងៃទី 17 ខែធ្នូ ឆ្នាំ 2026។
> - **ប្រភពសំខាន់៖** Ultralytics YOLO27 Docs, Ultralytics YOLO26 Docs, និងក្រដាស YOLO26 (arXiv:2606.03748)។

### 20A.1 ចម្លើយខ្លី៖ តើអាចធ្វើ YOLO27 ហើយនិយាយអំពី YOLO26 បានឬទេ?

**បាទ អាច ហើយគួរធ្វើទាំងពីរផងដែរ** ប៉ុន្តែត្រូវបែងចែកតួនាទីឱ្យច្បាស់៖

| ប្រធានបទ | តួនាទីក្នុងរបាយការណ៍ | ស្ថានភាពជាក់ស្តែង |
|---|---|---|
| **YOLO27 Architecture** | ប្រធានបទសំខាន់ (main topic) | **Preview**; មិនទាន់មាន weights/code; គ្រោងចេញដើមឆ្នាំ 2027 |
| **YOLO26** | Released baseline និង practical context | ចេញផ្សាយខែមករា 2026; មាន weights; កូដប្រើ `yolo26s-seg.pt` |
| **កូដ Lab Exercise 1** | ការអនុវត្តជាក់ស្តែង | ប្រើ YOLO26s-seg (instance segmentation) |
| **Sample Video Summary** | សម្ភារៈយោងរបស់លោកគ្រូ | និយាយអំពី YOLO26; ត្រូវកែពាក្យបច្ចេកទេសមួយចំនួនឱ្យត្រឹមត្រូវ |

**ហេតុអ្វីត្រូវនិយាយទាំងពីរ?** ព្រោះ៖

1. **YOLO27 ជាប្រធានបទដែលលោកគ្រូចង់បាន** — ដូច្នេះផ្នែក architecture សំខាន់ត្រូវផ្តោតលើ YOLO27។
2. **YOLO27 មិនទាន់អាចរត់បាន** — គ្មាន weights, code ឬ package support នៅឡើយទេ; ដូច្នេះលទ្ធផល benchmark ទាំងអស់ជា **preliminary**។
3. **YOLO26 ជា released baseline** — វាជា version ចេញផ្សាយចុងក្រោយ ដែលអាចយកមកប្រៀបធៀបជាមួយ YOLO27 បាន និងជា model ដែលកូដប្រើជាក់ស្តែង។
4. **Sample Video Summary និយាយអំពី YOLO26** — ដូច្នេះការយល់ YOLO26 ជួយឱ្យអ្នកប្រើ summary របស់លោកគ្រូបានត្រឹមត្រូវ និងកែចំណុចមិនស៊ីជាមួយប្រភពផ្លូវការ។

> ⚠️ **ចំណាំសម្រាប់របាយការណ៍៖** សរសេរថា «YOLO27 ជា preview ដែលបានប្រកាស» មិនមែន «ខ្ញុំបាន train/run YOLO27» ទេ។ ការពិសោធន៍ជាក់ស្តែងក្នុងឯកសារនេះប្រើ **YOLO26s-seg**។

### 20A.2 សេចក្តីសង្ខេបសម្រាប់របាយការណ៍ (Report-Ready Summary)

**YOLO27** គឺជាគ្រួសារ YOLO ជំនាន់បន្ទាប់ដែល Ultralytics បានប្រកាសជា **preview**។ វាមាន **4 scales** (N, S, M, L) និងគាំទ្រ **7 tasks** ដូចជា detection, instance segmentation, semantic segmentation, depth estimation, classification, pose estimation និង oriented object detection (OBB)។ YOLO27 ប្រើ **ពីរ architecture paths** ក្រោម interface តែមួយ៖

- **N/S models** ប្រើ **streamlined CNN** ជាមួយ **dual-scale detection** (fine map សម្រាប់វត្ថុតូច និង coarse map សម្រាប់វត្ថុធំ) ដោយដក medium map ចេញ និងបន្ថែម **foreground alignment supervision** ពេល training។
- **M/L models** ប្រើ **query-based, NMS-free architecture** ដែលមាន **UltraViT backbone** (self-attention ក្នុង stage ជ្រៅបំផុត), **FPN/PAN neck** និង **transformer decoder** ដែល refine object queries ហើយបញ្ចេញ detection ដោយផ្ទាល់ដោយគ្មាន NMS។

**YOLO26** គឺជា version ដែល Ultralytics ចេញផ្សាយចុងក្រោយ (ខែមករា 2026; ក្រដាសខែមិថុនា 2026)។ វាមាន **5 scales** (n, s, m, l, x), **7 tasks**, និង **dual head** (one-to-many ជាមួយ NMS និង one-to-one សម្រាប់ NMS-free inference ជាជម្រើស)។ YOLO26 ដក **DFL** ចេញ (`reg_max=1`), បន្ត **anchor-free** design ពី YOLOv8/YOLO11, និងប្រើ training recipe ថ្មីរួមមាន **MuSGD**, **Progressive Loss** និង **STAL**។ កូដ Lab Exercise 1 ប្រើ **`yolo26s-seg.pt`**។

**ចំណាំអំពីលេខ benchmark៖** លេខទាំងអស់របស់ YOLO27 ជា **preliminary** ហើយអាចផ្លាស់ប្តូរមុនពេលចេញផ្សាយ។ លេខរបស់ YOLO26 មកពី Ultralytics Docs។ សូមមើលតារាងលម្អិតនៅផ្នែក 20A.4 និង 20A.5។

### 20A.3 YOLO27 Architecture (Main Focus)

#### 20A.3.1 ស្ថានភាព និងគ្រួសារ Model

| ព័ត៌មាន | YOLO27 |
|---|---|
| អ្នកបង្កើត | Ultralytics |
| ស្ថានភាព | **Preview** (មិនទាន់ចេញផ្សាយ) |
| កាលបរិច្ឆេទប៉ាន់ស្មាន | ដើមឆ្នាំ 2027 (គ្មានកាលបរិច្ឆេទច្បាស់លាស់) |
| Scales | **N, S, M, L** (4 scales; គ្មាន X ក្នុង preview) |
| Tasks | 7 tasks |
| Weights | មិនមាន |
| Code / package support | មិនមាន |
| Interface នាពេលអនាគត | `YOLO` class ដូច YOLO26 (តាមផែនការ) |
| ឯកសារយោង | Ultralytics YOLO27 Docs (preview) |

**Planned model filenames (មិនទាន់មានឯកសារពិត):**

| Task | Planned filenames | ចំណាំ |
|---|---|---|
| Detection | `yolo27n.pt` `yolo27s.pt` `yolo27m.pt` `yolo27l.pt` | N/S CNN; M/L query-based |
| Instance Segmentation | `yolo27n-seg.pt` `yolo27s-seg.pt` `yolo27m-seg.pt` `yolo27l-seg.pt` | ប្រើ two-design split |
| Semantic Segmentation | `yolo27n-sem.pt` `yolo27s-sem.pt` `yolo27m-sem.pt` `yolo27l-sem.pt` | CNN architecture |
| Depth Estimation | `yolo27n-depth.pt` `yolo27s-depth.pt` `yolo27m-depth.pt` `yolo27l-depth.pt` | CNN architecture |
| Classification | `yolo27n-cls.pt` `yolo27s-cls.pt` `yolo27m-cls.pt` `yolo27l-cls.pt` | CNN architecture |
| Pose / Keypoints | `yolo27n-pose.pt` `yolo27s-pose.pt` `yolo27m-pose.pt` `yolo27l-pose.pt` | ប្រើ two-design split |
| OBB | `yolo27n-obb.pt` `yolo27s-obb.pt` `yolo27m-obb.pt` `yolo27l-obb.pt` | CNN architecture |

> ⚠️ ឈ្មោះ file ខាងលើជា **planned names** ពី Ultralytics Docs។ នៅខែធ្នូ 2026 គ្មាន file ទាំងនេះទេ។ ការសរសេរ `YOLO("yolo27s-seg.pt")` នឹងបរាជ័យព្រោះ weights មិនមាន។

**Two architecture paths — តារាងតាម Task៖**

| Task | N / S | M / L |
|---|---|---|
| Detection | CNN + dual-scale detection | Query-based NMS-free + UltraViT |
| Instance Segmentation | CNN (two-design split) | Query-based (two-design split) |
| Pose Estimation | CNN (two-design split) | Query-based (two-design split) |
| Semantic Segmentation | CNN | CNN |
| Depth Estimation | CNN | CNN |
| Classification | CNN | CNN |
| OBB | CNN | CNN |

> 📌 តាម Ultralytics Docs៖ **two-design split** អនុវត្តលើ detection, instance segmentation និង pose estimation។ ចំណែក semantic segmentation, depth estimation, classification និង OBB ប្រើ **CNN architecture**។ ដូច្នេះកុំសរសេរថា «YOLO27 ទាំងអស់ជា query-based»។

#### 20A.3.2 Path A — N/S CNN with Dual-Scale Detection

```mermaid
flowchart TD
    I["Input image"] --> B["Streamlined CNN Backbone<br/>widened early high-resolution stage"]
    B --> F["Feature fusion<br/>fixed scaling to balance two scales"]
    F --> S1["Fine feature map<br/>small objects"]
    F --> S2["Coarse feature map<br/>large objects"]
    S1 --> H["Detection Head<br/>2 scales (medium map removed)"]
    S2 --> H
    H --> O1["Default: one-to-many + NMS"]
    H --> O2["Optional: NMS-free head<br/>nms=False"]
    B -.-> T["Training-only: Foreground Alignment branch<br/>removed at inference/export"]
```

**លក្ខណៈសំខាន់ៗ៖**

| លក្ខណៈ | ការពន្យល់ |
|---|---|
| **Streamlined CNN** | N/S ប្រើ CNN ស្រាលជាង M/L ដើម្បីឱ្យលឿន និងសមស្រប edge devices |
| **Dual-scale detection** | ទស្សន៍ទាយលើ **fine map** (វត្ថុតូច) និង **coarse map** (វត្ថុធំ) ដោយ **ដក medium map** ចេញ |
| **Fixed scaling on fused features** | ធ្វើឱ្យទំហំ feature ពីពីរ scale មានតុល្យភាពគ្នា |
| **Widened early stage** | ពង្រីក stage ដំបូងដែលមាន resolution ខ្ពស់ ដើម្បីចាប់លម្អិតវត្ថុតូច |
| **Foreground Alignment Supervision** | Branch ស្រាលដែលរៀនបែងចែក object/background គ្រប់ទីតាំង; ប្រើ **តែពេល training** ហើយដកចេញពេល inference/export |
| **NMS options** | N/S detection default ប្រើ one-to-many + NMS; `nms=False` ជ្រើស NMS-free head |

**ហេតុអ្វីដក medium map ចេញ?**

- Detection head ធម្មតាទស្សន៍ទាយលើ 3 feature maps (fine, medium, coarse)។
- N/S រក្សា **fine** (សម្រាប់វត្ថុតូច) និង **coarse** (សម្រាប់វត្ថុធំ) ហើយដក **medium** ចេញ។
- នេះកាត់បន្ថយការគណនានៅ detection head ដោយមិនបាត់ scale សំខាន់សម្រាប់វត្ថុតូច និងវត្ថុធំ។

**Foreground Alignment ធ្វើអ្វី?**

- វាជា branch បន្ថែមដែលរៀនសម្គាល់ «object» និង «background» នៅគ្រប់ទីតាំង។
- គោលបំណង៖ កាត់បន្ថយគម្លាតរវាង one-to-many supervision (ពេល training) និង one-to-one head (ពេល inference)។
- តាម Docs៖ វាកាត់បន្ថយគម្លាតពី **0.9/0.8 mAP** លើ YOLO26n/s មកត្រឹម **0.4 mAP** លើ YOLO27n/s។
- Branch នេះ **មិនប្រើពេល inference/export** ដូច្នេះមិនបន្ថែមការចំណាយទេ។

> 📌 តាម Docs៖ N/S detection ប្រើ one-to-many + NMS ជា default; ដើម្បីប្រើ NMS-free ត្រូវកំណត់ `nms=False`។ ភាពជាក់លាក់របស់ N/S អាចខុសគ្នាអាស្រ័យលើ head ដែលបានជ្រើស។

#### 20A.3.3 Path B — M/L Query-based NMS-free Architecture

```mermaid
flowchart TD
    I["Input image"] --> B["UltraViT Backbone<br/>self-attention in deepest stage"]
    B --> N["FPN / PAN Neck<br/>multi-scale feature fusion"]
    N --> D["Transformer Decoder<br/>fixed set of object queries"]
    D --> O["Final detections<br/>no NMS"]
```

**លក្ខណៈសំខាន់ៗ៖**

| លក្ខណៈ | ការពន្យល់ |
|---|---|
| **Query-based detection** | ជំនួស dense prediction ដោយប្រើ **fixed set of object queries** |
| **Transformer decoder** | Refine object queries ជាបន្តបន្ទាប់ ហើយបញ្ចេញ detection ដោយផ្ទាល់ |
| **NMS-free** | មិនត្រូវការ NMS post-processing ទេ ព្រោះ decoder បញ្ចេញ final detections ដោយផ្ទាល់ |
| **UltraViT backbone** | ប្រើ **self-attention** ក្នុង stage ជ្រៅបំផុត ដើម្បីចាប់ global context |
| **FPN / PAN neck** | រួមបញ្ចូល feature ពីច្រើន scale មុនបញ្ចូលទៅ decoder |
| **Larger scales** | M/L លើកទម្ងន់ accuracy ជាង N/S ហើយសមស្រប GPU deployment |

**M/L លើ Detection (preliminary)៖**

| Model | mAP50-95 (640) | Latency RTX PRO 6000 TensorRT11 | Params | FLOPs |
|---|---|---|---|---|
| YOLO27m | 56.4 | 1.01 ms | 24.6M | 64.6B |
| YOLO27l | 60.5 | 1.86 ms | 72.3M | 166.7B |

> 📌 YOLO27l ឈានដល់ **61.4 mAP** នៅ input **800 pixels** (ប្រហែល 2.4 ms លើ RTX PRO 6000)។ តួលេខទាំងនេះជា **preliminary** ហើយមិនអាចយកទៅប្រៀបធៀបផ្ទាល់ជាមួយ latency របស់ YOLO26 លើ T4 បានទេ ព្រោះ hardware ខុសគ្នា។

#### 20A.3.4 YOLO27 vs YOLO26 — Architecture Comparison

| លក្ខណៈ | YOLO26 | YOLO27 |
|---|---|---|
| ស្ថានភាព | ចេញផ្សាយ (Jan 2026) | Preview (គ្រោងដើមឆ្នាំ 2027) |
| Scales | n / s / m / l / x | N / S / M / L |
| Detection architecture | CNN dense (YOLO11-based) | N/S: CNN dual-scale; M/L: query-based NMS-free |
| Backbone | C3k2 + SPPF + C2PSA | N/S: streamlined CNN + widened early stage; M/L: UltraViT |
| Neck | PAN-FPN + attention layer មួយ | M/L: FPN/PAN; N/S: fused features |
| NMS | Dual head; default one-to-many + NMS; `nms=False` ជា NMS-free | N/S: default one-to-many + NMS, optional `nms=False`; M/L: NMS-free |
| DFL | ដកចេញ (`reg_max=1`) | មិនបានបញ្ជាក់ក្នុង preview docs; កុំសន្និដ្ឋាន |
| Training innovations | MuSGD, Progressive Loss, STAL | N/S: Foreground Alignment Supervision; ផ្សេងៗមិនទាន់បញ្ជាក់ពេញលេញ |
| Tasks | 7 tasks | 7 tasks; two-design split សម្រាប់ detection/seg/pose |
| Weights | មាន | មិនមាន |
| Params (detection) | 2.4M–55.7M | 3.0M–72.3M (preliminary) |
| mAP (detection, COCO) | 40.9–57.5 | 42.6–60.5 នៅ 640 (preliminary) |
| ការប្រើក្នុងកូដ | `yolo26s-seg.pt` | មិនអាចរត់បាននៅឡើយ |

> ⚠️ **សំខាន់៖** YOLO27 មិនមែនជា «YOLO26 បន្ថែម scale» ទេ។ វាមានរចនាសម្ព័ន្ធខុសគ្នាច្បាស់លាស់រវាង N/S (CNN dual-scale) និង M/L (query-based + UltraViT)។ ដូច្នេះពេលសរសេររបាយការណ៍ ត្រូវពន្យល់ពីរផ្លូវនេះដាច់ដោយឡែក។

### 20A.4 YOLO26 — Released Baseline, Models និង Parameters

ផ្នែកនេះសង្ខេប YOLO26 ដែលជា **released baseline** និងជា model ដែលកូដប្រើ។ វាមិនមែនជាប្រធានបទសំខាន់ជាង YOLO27 ទេ ប៉ុន្តែវាជាប្រភពទិន្នន័យដែលអាចផ្ទៀងផ្ទាត់បាន និងជា context សម្រាប់ការប្រៀបធៀប។

#### 20A.4.1 Tasks និង Model Files

| Task | Model suffixes | ចំណាំ |
|---|---|---|
| Detection | `yolo26n.pt` `yolo26s.pt` `yolo26m.pt` `yolo26l.pt` `yolo26x.pt` | 5 scales |
| Instance Segmentation | `yolo26n-seg.pt` … `yolo26x-seg.pt` | កូដប្រើ `yolo26s-seg.pt` |
| Semantic Segmentation | `yolo26n-sem.pt` … `yolo26x-sem.pt` | Cityscapes 19 classes |
| Depth Estimation | `yolo26n-depth.pt` … `yolo26x-depth.pt` | NYU Depth V2 |
| Classification | `yolo26n-cls.pt` … `yolo26x-cls.pt` | ImageNet 1000 classes |
| Pose / Keypoints | `yolo26n-pose.pt` … `yolo26x-pose.pt` | COCO person |
| OBB | `yolo26n-obb.pt` … `yolo26x-obb.pt` | DOTAv1 |

#### 20A.4.2 YOLO26 Detection Models (COCO)

| Model | Input | mAP50-95 | mAP50-95 (E2E) | CPU ONNX | T4 TensorRT10 | Params | FLOPs |
|---|---|---|---|---|---|---|---|
| YOLO26n | 640 | 40.9 | 40.1 | 38.9 ms | 1.7 ms | 2.4M | 5.5B |
| YOLO26s | 640 | 48.6 | 47.8 | 87.2 ms | 2.5 ms | 9.5M | 20.9B |
| YOLO26m | 640 | 53.1 | 52.5 | 220.0 ms | 4.7 ms | 20.4M | 68.4B |
| YOLO26l | 640 | 55.0 | 54.4 | 286.2 ms | 6.2 ms | 24.8M | 86.8B |
| YOLO26x | 640 | 57.5 | 56.9 | 525.8 ms | 11.8 ms | 55.7M | 194.4B |

> 📌 តួលេខ Params/FLOPs ជា **fused model** បន្ទាប់ពី Conv/BatchNorm folding និងការដក detection branch ដែលមិនប្រើ។ Checkpoint ពេញអាចបង្ហាញចំនួនខ្ពស់ជាង។

#### 20A.4.3 YOLO26 Instance Segmentation Models (COCO)

| Model | Input | Box mAP50-95 (E2E) | Mask mAP50-95 (E2E) | CPU ONNX | T4 TensorRT10 | Params | FLOPs |
|---|---|---|---|---|---|---|---|
| YOLO26n-seg | 640 | 39.6 | 33.9 | 53.3 ms | 2.1 ms | 2.7M | 9.3B |
| YOLO26s-seg | 640 | 47.3 | 40.0 | 118.4 ms | 3.3 ms | 10.4M | 34.5B |
| YOLO26m-seg | 640 | 52.5 | 44.1 | 328.2 ms | 6.7 ms | 23.6M | 121.7B |
| YOLO26l-seg | 640 | 54.4 | 45.5 | 387.0 ms | 8.0 ms | 28.0M | 140.1B |
| YOLO26x-seg | 640 | 56.5 | 47.0 | 787.0 ms | 16.4 ms | 62.8M | 314.0B |

> 📌 កូដ Lab Exercise 1 ប្រើ **`yolo26s-seg.pt`** ដែលមាន **10.4M params** (fused), **34.5B FLOPs**, **47.3 box mAP**, **40.0 mask mAP** និង **3.3 ms** លើ T4 TensorRT។ លេខទាំងនេះជាតម្លៃ E2E ពី Ultralytics Docs។

#### 20A.4.4 YOLO26 — គ្រប់ Tasks ក្នុងតារាងតែមួយ

| Task | Params range (n→x) | FLOPs range (n→x) | Metric range (n→x) |
|---|---|---|---|
| Detection | 2.4M–55.7M | 5.5B–194.4B | mAP50-95: 40.9–57.5 |
| Instance Segmentation | 2.7M–62.8M | 9.3B–314.0B | Box 39.6–56.5; Mask 33.9–47.0 |
| Semantic Segmentation | 1.6M–40.1M | 23.8B–866.9B | mIoU: 78.3–83.6 |
| Depth Estimation | 6.3M–57.0M | 46.9B–301.7B | δ1: 0.882–0.933 |
| Classification | 2.8M–29.6M | 0.4B–13.5B | Top-1: 71.4–79.9 |
| Pose | 2.9M–57.6M | 7.6B–202.3B | mAPpose: 57.2–71.6 |
| OBB | 2.4M–57.6M | 14.8B–520.1B | mAP50-95: 52.4–56.7 |

#### 20A.4.5 YOLO26 — អ្វីដែលថ្មី និងអ្វីដែលបន្តពីមុន

តារាងនេះសំខាន់សម្រាប់កែភាពមិនច្បាស់ក្នុង Sample Video Summary៖

| Component | ស្ថានភាពក្នុង YOLO26 | ការពន្យល់ |
|---|---|---|
| **Anchor-free** | បន្តពី YOLOv8/YOLO11 | YOLO26 ជា anchor-free ប៉ុន្តែ **មិនមែនជា version ដំបូង** ដែលដក anchor ទេ |
| **DFL removal** | ថ្មីក្នុង YOLO26 | `reg_max=1`; direct regression + L1 |
| **Dual head** | ថ្មីក្នុង YOLO26 (បន្តគំនិតពី YOLOv10) | one-to-many + one-to-one; NMS-free ជាជម្រើស |
| **MuSGD** | ថ្មី | Muon + SGD hybrid optimizer |
| **Progressive Loss** | ថ្មី | ផ្លាស់ទម្ងន់រវាង one-to-many និង one-to-one branch |
| **STAL** | ថ្មី | small-target-aware label assignment |
| **C3k2, SPPF, C2PSA** | បន្តពី YOLO11 | backbone blocks |
| **Multi-scale Proto + Aux Semantic Loss** | ថ្មីសម្រាប់ segmentation | auxiliary branch ដកចេញពេល inference/export |
| **RLE (Pose)** | ថ្មី | uncertainty-aware keypoint regression |
| **Angle loss (OBB)** | ថ្មី | ដោះស្រាយ angle ambiguity |
| **7 Tasks** | គ្រួសារធំទូលាយជាង YOLO11 | បន្ថែម semantic segmentation និង depth estimation |

### 20A.5 YOLO27 — Models, Parameters និង Benchmarks (Preliminary)

> ⚠️ **អានមុនប្រើលេខ៖**
>
> - គ្រប់លេខក្នុងផ្នែកនេះជា **preliminary research results** ពី Ultralytics YOLO27 preview docs ហើយអាចផ្លាស់ប្តូរមុនពេលចេញផ្សាយ។
> - គ្មាន weights ឬ code សម្រាប់ YOLO27 នៅខែធ្នូ 2026 ទេ។
> - Params និង FLOPs ជាតម្លៃ **fused model** បន្ទាប់ពី Conv/BatchNorm folding និងការដក detection branch ដែលមិនប្រើ។
> - Detection, instance segmentation និង pose ប្រើ **NMS-free head (`nms=False`)**; ភាពជាក់លាក់របស់ N/S អាចខុសគ្នាតាម head ដែលបានជ្រើស។
> - FLOPs របស់ M/L រួមបញ្ចូល **decoder attention matrix multiplications**។
> - Pretrained checkpoints ពេញអាចបង្ហាញ Params ខ្ពស់ជាង។

#### 20A.5.1 Detection (COCO, input 640)

| Model | mAP50-95 | CPU ONNX | RTX PRO 6000 TensorRT11 | Params | FLOPs |
|---|---|---|---|---|---|
| YOLO27n | 42.6 | 16.1 ms | 0.44 ms | 3.0M | 7.2B |
| YOLO27s | 50.1 | 33.2 ms | 0.64 ms | 11.8M | 28.2B |
| YOLO27m | 56.4 | 74.8 ms | 1.01 ms | 24.6M | 64.6B |
| YOLO27l | 60.5 | 149.6 ms | 1.86 ms | 72.3M | 166.7B |

- YOLO27l នៅ input **800 pixels** ឈានដល់ **61.4 mAP** ជាមួយ latency ប្រហែល **2.4 ms** លើ RTX PRO 6000។
- YOLO27 មិនមាន scale X ក្នុង preview ទេ។

#### 20A.5.2 Instance Segmentation (COCO, input 640)

| Model | Box mAP50-95 | Mask mAP50-95 | CPU ONNX | RTX PRO 6000 TensorRT11 | Params | FLOPs |
|---|---|---|---|---|---|---|
| YOLO27n-seg | 42.3 | 36.4 | 22.0 ms | 0.51 ms | 3.0M | 11.2B |
| YOLO27s-seg | 50.0 | 42.5 | 45.8 ms | 0.75 ms | 11.6M | 43.1B |
| YOLO27m-seg | 55.5 | 47.3 | 107.7 ms | 1.21 ms | 26.9M | 114.2B |
| YOLO27l-seg | 60.0 | 50.8 | 202.0 ms | 2.11 ms | 75.2M | 220.8B |

#### 20A.5.3 Pose Estimation និង OBB

| Task | Model | Input | mAP50-95 | mAP50 | CPU ONNX | RTX PRO 6000 | Params | FLOPs |
|---|---|---|---|---|---|---|---|---|
| Pose (COCO) | YOLO27n-pose | 640 | 60.3 | 85.0 | 19.6 ms | 0.48 ms | 3.1M | 9.2B |
| Pose (COCO) | YOLO27s-pose | 640 | 66.7 | 88.6 | 36.6 ms | 0.69 ms | 11.2M | 31.1B |
| Pose (COCO) | YOLO27m-pose | 640 | 73.3 | 91.0 | 85.8 ms | 1.14 ms | 24.6M | 68.1B |
| Pose (COCO) | YOLO27l-pose | 640 | 76.1 | 92.4 | 203.9 ms | 2.26 ms | 74.2M | 183.3B |
| OBB (DOTAv1) | YOLO27n-obb | 1024 | 54.0 | 80.3 | 42.6 ms | 0.56 ms | 3.0M | 19.7B |
| OBB (DOTAv1) | YOLO27s-obb | 1024 | 55.8 | 81.6 | 88.2 ms | 0.97 ms | 10.9M | 76.6B |
| OBB (DOTAv1) | YOLO27m-obb | 1024 | 55.9 | 82.6 | 188.0 ms | 1.68 ms | 22.8M | 221.7B |
| OBB (DOTAv1) | YOLO27l-obb | 1024 | 57.2 | 82.7 | 455.8 ms | 3.84 ms | 68.7M | 622.6B |

> 📌 តាម Docs៖ OBB ប្រើ **CNN architecture** ទោះបីជា M/L ក៏ដោយ មិនមែន query-based ទេ។

#### 20A.5.4 Semantic Segmentation (Cityscapes, input 1024×2048)

| Model | mIoU | CPU ONNX | RTX PRO 6000 TensorRT11 | Params | FLOPs |
|---|---|---|---|---|---|
| YOLO27n-sem | 78.8 | 95.6 ms | 0.70 ms | 2.0M | 34.0B |
| YOLO27s-sem | 81.2 | 169.6 ms | 1.21 ms | 7.8M | 131.5B |
| YOLO27m-sem | 82.4 | 336.9 ms | 2.18 ms | 16.1M | 385.4B |
| YOLO27l-sem | 83.8 | 787.1 ms | 5.56 ms | 44.8M | 1085.8B |

#### 20A.5.5 Depth Estimation (NYU Depth V2, input 768)

| Model | δ1 NYU | CPU ONNX | RTX PRO 6000 TensorRT11 | Params | FLOPs |
|---|---|---|---|---|---|
| YOLO27n-depth | 0.8314 | 47.2 ms | 0.79 ms | 5.4M | 49.3B |
| YOLO27s-depth | 0.8682 | 72.1 ms | 0.97 ms | 13.0M | 77.3B |
| YOLO27m-depth | 0.8652 | 120.2 ms | 1.34 ms | 23.4M | 143.6B |
| YOLO27l-depth | 0.8711 | 253.7 ms | 2.65 ms | 59.3M | 341.8B |

> 📌 Docs ក៏រាយការណ៍ផងដែរនូវ δ1 លើ KITTI-580 និង benchmark mean។ តារាងនេះបង្ហាញតែ δ1 NYU ដើម្បីខ្លី។

#### 20A.5.6 Classification (ImageNet, input 224)

| Model | CPU ONNX | RTX PRO 6000 TensorRT11 | Params | FLOPs |
|---|---|---|---|---|
| YOLO27n-cls | 1.9 ms | 0.18 ms | 2.9M | 0.5B |
| YOLO27s-cls | 3.1 ms | 0.22 ms | 6.9M | 1.7B |
| YOLO27m-cls | 6.0 ms | 0.29 ms | 12.4M | 6.1B |
| YOLO27l-cls | 16.7 ms | 0.56 ms | 32.8M | 18.5B |

> ⚠️ តារាង preview របស់ Ultralytics មិនបានរាយ Top-1/Top-5 accuracy សម្រាប់ YOLO27 classification ទេ។ ដូច្នេះកុំបង្កើតលេខ accuracy ដោយខ្លួនឯង។

#### 20A.5.7 YOLO26 vs YOLO27 — Detection Models ប្រៀបធៀប

| Scale | YOLO26 Params | YOLO26 FLOPs | YOLO26 mAP (NMS) | YOLO26 mAP (E2E) | YOLO27 Params | YOLO27 FLOPs | YOLO27 mAP (NMS-free) |
|---|---|---|---|---|---|---|---|
| n | 2.4M | 5.5B | 40.9 | 40.1 | 3.0M | 7.2B | 42.6 |
| s | 9.5M | 20.9B | 48.6 | 47.8 | 11.8M | 28.2B | 50.1 |
| m | 20.4M | 68.4B | 53.1 | 52.5 | 24.6M | 64.6B | 56.4 |
| l | 24.8M | 86.8B | 55.0 | 54.4 | 72.3M | 166.7B | 60.5 |
| x | 55.7M | 194.4B | 57.5 | 56.9 | — | — | — |

> ⚠️ **កុំប្រៀបធៀប latency ដោយផ្ទាល់៖** YOLO26 វាស់លើ **T4 TensorRT10**; YOLO27 វាស់លើ **RTX PRO 6000 TensorRT11**។ ក្នុងតារាងនេះ YOLO26 មានទាំង mAP ជាមួយ NMS (default) និង mAP E2E (NMS-free path) ដើម្បីងាយស្រួលប្រៀបធៀបជាមួយ YOLO27 ដែលប្រើ NMS-free head ជា preliminary។ ដូច្នេះលេខទាំងនេះបង្ហាញ **trend** ប៉ុណ្ណោះ មិនមែនការប្រៀបធៀប hardware ស្មើគ្នាទេ។

#### 20A.5.8 YOLO26 vs YOLO27 — Segmentation Models ប្រៀបធៀប

| Scale | YOLO26 Params | YOLO26 FLOPs | YOLO26 Box/Mask | YOLO27 Params | YOLO27 FLOPs | YOLO27 Box/Mask |
|---|---|---|---|---|---|---|
| n | 2.7M | 9.3B | 39.6 / 33.9 | 3.0M | 11.2B | 42.3 / 36.4 |
| s | 10.4M | 34.5B | 47.3 / 40.0 | 11.6M | 43.1B | 50.0 / 42.5 |
| m | 23.6M | 121.7B | 52.5 / 44.1 | 26.9M | 114.2B | 55.5 / 47.3 |
| l | 28.0M | 140.1B | 54.4 / 45.5 | 75.2M | 220.8B | 60.0 / 50.8 |
| x | 62.8M | 314.0B | 56.5 / 47.0 | — | — | — |

> 📌 លេខ YOLO26 ជា E2E; លេខ YOLO27 ជា preliminary និងប្រើ NMS-free head។ សូមយោងតារាង 20A.4.3 និង 20A.5.2 សម្រាប់ប្រភពលម្អិត។

### 20A.6 ការកែសម្រួល Sample Video Summary ឱ្យត្រឹមត្រូវ

Sample Video Summary ដែលលោកគ្រូផ្តល់ឱ្យមានទិសដៅត្រឹមត្រូវជាទូទៅ ប៉ុន្តែពាក្យបច្ចេកទេសមួយចំនួនចាំបាច់ត្រូវកែ ដើម្បីកុំឱ្យខុសពី paper/docs និងពេលត្រូវឆ្លើយសំណួរ។ តារាងខាងក្រោមនេះជាការកែសម្រួលសម្រាប់របាយការណ៍។

| # | ចំណុចក្នុង Sample Summary | ការកែសម្រួលត្រឹមត្រូវ | ប្រភព / ហេតុផល |
|---|---|---|---|
| 1 | YOLO26 ជា model ចុងក្រោយបំផុតរបស់ Ultralytics | គិតត្រឹម 17 ធ្នូ 2026 YOLO26 ជា **latest released**; YOLO27 ជា **preview** ដែលគ្រោងចេញដើមឆ្នាំ 2027 | Ultralytics Models index; YOLO27 Docs |
| 2 | YOLO26 ត្រូវបានរចនាសម្រាប់ edge devices ជាចម្បង | YOLO26 សង្កត់ធ្ងន់លើ **deployment efficiency** និង edge optimization ប៉ុន្តែវាជា family មាន 5 scales (n→x) សម្រាប់ resource constraints ផ្សេងៗគ្នា; មិនមែនសម្រាប់តែ edge ទេ | YOLO26 Docs; YOLO26 paper |
| 3 | Earlier YOLO versions focused largely on accuracy | YOLO មានគោលដៅ real-time/speed តាំងពី YOLOv1 មក; YOLO26 បន្ថែមការផ្តោតលើ end-to-end deployment, NMS-free option និង training recipe ថ្មី | YOLOv1 paper; YOLO26 paper |
| 4 | Elimination of anchor boxes / moves to anchor-free | YOLO26 ជា **anchor-free** ប៉ុន្តែ anchor-free មានរួចហើយក្នុង **YOLOv8** និង YOLO11; មិនមែនជា novelty របស់ YOLO26 ទេ | YOLOv8 Docs; YOLO26 paper |
| 5 | End-to-end NMS-free inference / removing NMS entirely | YOLO26 មាន **dual head**: one-to-many (default, ប្រើ NMS) និង one-to-one (NMS-free, បើកដោយ `nms=False`)។ Default predict/val ប្រើ one-to-many + NMS | YOLO26 Docs; YOLO26 paper |
| 6 | NMS removal reduces latency and makes runtime predictable | ត្រឹមត្រូវសម្រាប់ **NMS-free path** ប៉ុណ្ណោះ; មិនមែនគ្រប់ YOLO26 inference ទេ ព្រោះ default path នៅតែមាន NMS | YOLO26 Docs |
| 7 | Progressive Loss balances classification, localization, objectness losses | Progressive Loss ផ្លាស់ទម្ងន់ loss រវាង **one-to-many branch** និង **one-to-one branch** តាម epoch។ YOLOv8+/YOLO26 មិនមាន objectness branch ដាច់ដោយឡែកទេ | YOLO26 paper Sec 3.3.2; YOLOv8 Docs |
| 8 | MUSGD ជា SGD + momentum techniques | MuSGD = **Muon + SGD**; Muon ប្រើ momentum និង orthogonalization; 1D params ប្រើ pure SGD។ ឈ្មោះផ្លូវការគឺ **MuSGD** | YOLO26 paper Sec 3.3.1 |
| 9 | Removing DFL cuts complexity without accuracy loss | ការដក DFL តែឯងធ្វើឱ្យ YOLO11s ថយ 0.6 AP (47.0→46.4); L1 (+0.2), STAL (+0.2) និង neck refinement (+0.2) សងត្រលប់មក 47.0។ ដូច្នេះ «គ្មានការថយ accuracy» គឺដោយសារ recipe រួម | YOLO26 paper Table 2 / ablation |
| 10 | STAL improves tiny or occluded objects | STAL ផ្តោតលើវត្ថុតូច/tiny និងការធានា positive assignment; **occlusion** មិនមែនជាបញ្ហាដែល STAL ដោះស្រាយជាក់លាក់ទេ | YOLO26 paper Sec 3.3.3 |
| 11 | Five size variants N, S, M, L, XL | Suffix ផ្លូវការគឺ **n, s, m, l, x**; x = extra-large។ «XL» មិនមែនជា suffix នៃ filename ផ្លូវការទេ | YOLO26 Docs |
| 12 | Supports detection, segmentation, pose, OBB, classification | YOLO26 ក៏គាំទ្រ **semantic segmentation** និង **depth estimation** ផងដែរ — សរុប **7 tasks** | YOLO26 Docs |
| 13 | YOLO26 is a paradigm shift removing NMS and anchors | ការពិពណ៌នាត្រឹមត្រូវជាង៖ YOLO26 ជាការវិវត្តន៍ដែលមាន dual head/NMS-free option, DFL-free និង training recipe ថ្មី; anchor-free បន្តពី YOLOv8+ ហើយ NMS នៅតែមានក្នុង default path | Synthesis ពី YOLO26 Docs + paper |
| 14 | Outputs saved in runs/detect/predict etc. | ត្រឹមត្រូវ; ប៉ុន្តែ folder អាស្រ័យ task ដូចជា `runs/segment/predict`, `runs/pose/predict`, `runs/classify/predict` | Ultralytics Predict Docs |
| 15 | Progressive loss improves generalization | Paper ពន្យល់ថា Progressive Loss ជួយ shift supervision ទៅ one-to-one inference head និងធ្វើឱ្យ training-inference alignment ប្រសើរជាង។ គួរសរសេរថា «stable training / better alignment» ជាជាងអះអាងថា «better generalization» ដោយគ្មានលទ្ធផលវាស់ | YOLO26 paper Sec 3.3.2 |

> 📌 **ចំណាំ៖** ការកែនេះមិនមែនជាការរិះគន់លោកគ្រូទេ។ វាគ្រាន់តែជាការធ្វើឱ្យពាក្យបច្ចេកទេសស៊ីជាមួយប្រភពផ្លូវការ ដើម្បីការពារពេលសួរ viva ឬពេលគ្រូពិនិត្យលេខ benchmark។

### 20A.7 អត្ថបទត្រៀមចម្លងទៅរបាយការណ៍

#### ក. YOLO26 — Released Baseline

YOLO26 គឺជាគ្រួសារ YOLO ដែល Ultralytics ចេញផ្សាយក្នុងខែមករា 2026។ វាមាន 5 scales (n, s, m, l, x) និងគាំទ្រ 7 tasks រួមមាន detection, instance segmentation, semantic segmentation, depth estimation, classification, pose estimation និង OBB។ YOLO26 ប្រើ dual head ដែលមាន one-to-many head (ប្រើ NMS ជា default) និង one-to-one head (អាចប្រើ NMS-free ដោយ `nms=False`)។ វាដក DFL ចេញ (`reg_max=1`) ហើយប្រើ training recipe ថ្មីរួមមាន MuSGD, Progressive Loss និង STAL។ កូដ Lab Exercise 1 ប្រើ `yolo26s-seg.pt` សម្រាប់ instance segmentation។

#### ខ. YOLO27 — Main Architecture (Preview)

YOLO27 គឺជាគ្រួសារ YOLO ជំនាន់បន្ទាប់ដែល Ultralytics បានប្រកាសជា preview ហើយគ្រោងចេញផ្សាយនៅដើមឆ្នាំ 2027។ វាមាន 4 scales (N, S, M, L) និងគាំទ្រ 7 tasks ដូច YOLO26 ប៉ុន្តែប្រើពីរ architecture paths។ N/S ប្រើ streamlined CNN ជាមួយ dual-scale detection (fine map និង coarse map ដោយដក medium map ចេញ), ពង្រីក early high-resolution stage និងបន្ថែម foreground alignment supervision ពេល training។ M/L ប្រើ query-based NMS-free architecture ដែលមាន UltraViT backbone (self-attention ក្នុង stage ជ្រៅបំផុត), FPN/PAN neck និង transformer decoder ដែល refine object queries ហើយបញ្ចេញ detection ដោយផ្ទាល់ដោយគ្មាន NMS។ តាម Docs នៃ preview នេះ YOLO27 ឈានដល់ 42.6–60.5 mAP លើ COCO នៅ 640 pixels ជាមួយ 3.0–72.3M parameters ហើយ YOLO27l ឈានដល់ 61.4 mAP នៅ 800 pixels។ ទោះយ៉ាងណា លេខទាំងនេះជា preliminary ហើយ weights/code មិនទាន់មាននៅឡើយទេ។

#### គ. ហេតុអ្វីនិយាយទាំង YOLO27 និង YOLO26?

ការលើក YOLO26 មកនិយាយជាមួយ YOLO27 មិនមែនជាការបង្វែរប្រធានបទទេ។ YOLO27 ជាប្រធានបទសំខាន់ដែលត្រូវពន្យល់ពី architecture ដែលបានគ្រោងទុក ខណៈ YOLO26 ជា released baseline ដែលអាចយកមកប្រៀបធៀប និងជា model ដែលកូដជាក់ស្តែងប្រើ។ ដោយសារ YOLO27 មិនទាន់មាន weights ការពិសោធន៍ជាក់ស្តែងក្នុងឯកសារនេះត្រូវប្រើ YOLO26s-seg។

#### ឃ. English Short Version (សម្រាប់ Abstract)

YOLO27 is Ultralytics' upcoming YOLO family (preview, expected in early 2027). It has four scales (N/S/M/L) and uses two architecture paths: a streamlined CNN with dual-scale detection for N/S, and a query-based NMS-free transformer decoder with an UltraViT backbone and FPN/PAN neck for M/L. YOLO26 is the latest released family (January 2026); it has five scales (n/s/m/l/x), a dual head with optional NMS-free inference (`nms=False`), DFL-free box regression, and a training recipe based on MuSGD, Progressive Loss and STAL. The provided implementation uses YOLO26s-seg because YOLO27 weights are not yet available.

### 20A.8 លំដាប់ដែលគួរដាក់ក្នុងរបាយការណ៍

| លំដាប់ | ផ្នែក | ខ្លឹមសារសំខាន់ |
|---|---|---|
| 1 | Introduction | បញ្ហា object detection, គោលបំណង, ហេតុអ្វីសិក្សា YOLO27 |
| 2 | Background | One-stage vs two-stage, IoU, mAP, NMS, anchor-free |
| 3 | YOLO26 Released Baseline | Architecture, dual head, DFL-free, MuSGD, Progressive Loss, STAL, models/params |
| 4 | YOLO27 Architecture (Main) | N/S CNN dual-scale, M/L query-based + UltraViT, foreground alignment, two-design split, models/params preliminary |
| 5 | YOLO26 vs YOLO27 | ប្រៀបធៀប architecture, scales, params, mAP, NMS, status |
| 6 | Practical Implementation | កូដ Lab Exercise 1 ជាមួយ YOLO26s-seg; preprocessing, inference, results, FPS |
| 7 | Discussion | អត្ថប្រយោជន៍, ដែនកំណត់, preliminary status, ការមិនអាចរត់ YOLO27 |
| 8 | Conclusion & Future Work | សេចក្តីសន្និដ្ឋាន; YOLO27 ជា future work និងអ្វីដែលត្រូវរង់ចាំ |

**Thesis មួយប្រយោគសម្រាប់របាយការណ៍៖**

> «YOLO27 ជា architecture ជំនាន់បន្ទាប់ដែលប្រកាសជា preview ជាមួយពីរផ្លូវគឺ CNN សម្រាប់ N/S និង query-based NMS-free សម្រាប់ M/L ខណៈ YOLO26 ជា released baseline ដែលកូដជាក់ស្តែងប្រើ ហើយត្រូវប្រើជាមួយការបែងចែក status ឱ្យច្បាស់។»

### 20A.9 ប្រភពសម្រាប់ផ្នែកនេះ

- Ultralytics. *YOLO27 (preview).* [https://docs.ultralytics.com/models/yolo27/](https://docs.ultralytics.com/models/yolo27/)
- Ultralytics. *YOLO26.* [https://docs.ultralytics.com/models/yolo26/](https://docs.ultralytics.com/models/yolo26/)
- Jocher, G., et al. (2026). *Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models.* [https://arxiv.org/abs/2606.03748](https://arxiv.org/abs/2606.03748)
- Ultralytics. *Models Supported by Ultralytics.* [https://docs.ultralytics.com/models/](https://docs.ultralytics.com/models/)
- Ultralytics. *Instance Segmentation with Ultralytics YOLO.* [https://docs.ultralytics.com/tasks/segment/](https://docs.ultralytics.com/tasks/segment/)
- Ultralytics. *YOLOv8.* [https://docs.ultralytics.com/models/yolov8/](https://docs.ultralytics.com/models/yolov8/)

> ការចូលមើលគេហទំព័រទាំងអស់៖ ថ្ងៃទី 17 ខែធ្នូ ឆ្នាំ 2026។ លេខ YOLO27 ទាំងអស់ជា preliminary ហើយអាចផ្លាស់ប្តូរមុនពេលចេញផ្សាយផ្លូវការ។

---

## 21. ការពន្យល់កូដជាក់ស្តែង

### 21.1 ទិដ្ឋភាពទូទៅនៃកូដ

File៖ `yolo/Lab Exercise1 Live Webcam Segmentation using YOLO.py`

កូដនេះធ្វើ៖

1. បើក webcam។
2. អាន frame ជាបន្តបន្ទាប់។
3. ដំណើរការ YOLO26s-seg លើ frame នីមួយៗ។
4. គូរ box, mask, class និង confidence។
5. បង្ហាញ FPS។
6. ចេញពេលចុច `q`។

```mermaid
flowchart TD
    A["ចាប់ផ្តើម"] --> B["Load YOLO26s-seg"]
    B --> C["បើក Webcam (index 0)"]
    C --> D["អាន frame"]
    D --> E{"ret?"}
    E -->|ទេ| F["បង្ហាញ error និងចេញ"]
    E -->|បាទ| G["model.predict(conf=0.5)"]
    G --> H["results[0].plot()"]
    H --> I["គណនា FPS"]
    I --> J["គូរ FPS"]
    J --> K["imshow"]
    K --> L{"ចុច q?"}
    L -->|បាទ| M["release + destroy"]
    L -->|ទេ| D
```

**Libraries ដែលប្រើ៖**

| Library | តួនាទី |
|---|---|
| `cv2` (opencv-python) | បើក webcam, អាន frame, គូរ និងបង្ហាញវីនដូ |
| `time` | គណនា FPS |
| `ultralytics` | ផ្តល់ class `YOLO` សម្រាប់ load model និង inference |

**ដំណើរការ Model Loading៖**

1. `YOLO("yolo26s-seg.pt")` បង្កើត object ពី **PyTorch checkpoint** `.pt`។
2. បើ file មិនមានក្នុង folder វានឹងទាញយកពី Ultralytics assets (ត្រូវការ internet លើកដំបូង)។
3. Suffix `-seg` បញ្ជាក់ task = **instance segmentation**; model នេះមាន **80 COCO classes**។
4. ឈ្មោះ `yolo26s-seg` អានជា៖ `YOLO` + `26` (គ្រួសារ) + `s` (scale **small**) + `-seg` (task)។
5. Ultralytics ជ្រើស GPU បើមាន; បើអត់ ប្រើ CPU។
6. ពេលហៅ `predict()` វាដំណើរការ **preprocess → inference → postprocess** ដោយស្វ័យប្រវត្តិ។

> 📌 `verbose=False` បិទ log សម្រាប់ frame នីមួយៗ ដើម្បីកុំឱ្យ console ពេញពេលរត់ real-time។

### 21.2 ការពន្យល់តាមបន្ទាត់

| បន្ទាត់ | កូដ | ការពន្យល់ |
|---|---|---|
| 17 | `import cv2` | OpenCV សម្រាប់ webcam និងការគូរ |
| 18 | `import time` | សម្រាប់គណនា FPS |
| 19 | `from ultralytics import YOLO` | API ផ្លូវការរបស់ Ultralytics |
| 24 | `model = YOLO("yolo26s-seg.pt")` | Load model; បើគ្មាន file វានឹង download |
| 29 | `cv2.VideoCapture(0, cv2.CAP_DSHOW)` | បើក camera index 0 ជាមួយ DirectShow (Windows) |
| 32–33 | `cap.set(...)` | ស្នើទំហំ 1280×720 (camera អាចមិនគោរព) |
| 38 | `prev_time = 0` | ចាប់ផ្តើមគណនា FPS (តម្លៃ 0 បង្កបញ្ហានៅ frame ដំបូង) |
| 43 | `while True:` | Loop អាន frame ជាបន្ត |
| 45 | `ret, frame = cap.read()` | អាន frame |
| 47–49 | `if not ret:` | បើអានមិនបាន → ចេញ |
| 54–58 | `model.predict(...)` | ដំណើរការ inference |
| 63 | `results[0].plot()` | គូរលទ្ធផលលើ frame |
| 68–70 | FPS | `1 / (current − prev)` |
| 72–80 | `cv2.putText` | សរសេរ FPS លើ frame |
| 85 | `cv2.imshow` | បង្ហាញវីនដូ |
| 88–89 | `waitKey` + `q` | ចេញពេលចុច q |
| 94–95 | `cap.release()` | បិទ camera និងវីនដូ |

### 21.3 ខ្លឹមសារកូដដើម (logic ដូចដើម)

```python
import cv2
import time
from ultralytics import YOLO

model = YOLO("yolo26s-seg.pt")

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

prev_time = 0

while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to access webcam")
        break

    results = model.predict(
        source=frame,
        conf=0.5,
        verbose=False
    )

    annotated_frame = results[0].plot()

    current_time = time.time()
    fps = 1 / (current_time - prev_time)
    prev_time = current_time

    cv2.putText(
        annotated_frame,
        f"FPS: {fps:.1f}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("YOLO Live Segmentation", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

> 📌 កូដខាងលើមាន **logic ដូច file ដើម** ដោយគ្រាន់តែដក comment និងបន្ទាត់ទំនេរខ្លះចេញដើម្បីខ្លី។ **ខ្ញុំមិនបានកែ file ដើមទេ**។

### 21.4 អ្វីដែលកើតឡើងនៅខាងក្នុង `model.predict()`

```mermaid
sequenceDiagram
    participant U as អ្នកប្រើ
    participant Y as YOLO
    participant P as Preprocess
    participant N as Network
    participant PP as Post-process

    U->>Y: predict(frame, conf=0.5)
    Y->>P: letterbox, BGR→RGB, normalize
    P->>N: tensor (1,3,640,640)
    N->>N: backbone → neck → head
    N->>PP: raw predictions
    PP->>PP: decode + conf + NMS
    PP->>Y: Results object
    Y->>U: list[Results]
```

ជំហានសំខាន់៖

1. **Preprocess** — letterbox, BGR→RGB, normalize។
2. **Inference** — forward pass។
3. **Postprocess** — decode box, threshold confidence, NMS។
4. **Return** — `Results` object ដែលមាន box, mask, class, speed។

### 21.5 អ្វីដែល `results[0]` មាន

```python
r = results[0]

r.orig_img      # រូបភាពដើម
r.boxes         # Boxes object
r.masks         # Masks object (seg)
r.keypoints     # Keypoints (pose)
r.probs         # Probabilities (classify)
r.names         # dict {class_id: name}
r.speed         # dict នៃ preprocess/inference/postprocess (ms)
```

| Field | អត្ថន័យ |
|---|---|
| `r.boxes.xyxy` | ប្រអប់ជា pixel |
| `r.boxes.xywh` | ប្រអប់ជា center + size |
| `r.boxes.conf` | ពិន្ទុជឿជាក់ |
| `r.boxes.cls` | class id |
| `r.masks.data` | binary masks |
| `r.masks.xy` | polygons |
| `r.speed["inference"]` | ពេលវេលា inference (ms) |

### 21.6 FPS ក្នុងកូដ

```python
current_time = time.time()
fps = 1 / (current_time - prev_time)
prev_time = current_time
```

នេះគឺជា **instantaneous FPS**៖ វាវាស់ពេលរវាង loop ពីរ។

**បញ្ហា៖**

1. `prev_time = 0` នៅដំបូង → `current_time − 0` ធំ → FPS ខ្ពស់មិនពិតនៅ frame ដំបូង។
2. វាវាស់ **loop ទាំងមូល** (អាន camera + inference + គូរ + បង្ហាញ) មិនមែនតែ inference។
3. វាអាចលោតញាប់ញ័រ (noisy)។

**ដំណោះស្រាយដែលប្រសើរជាង៖**

```python
prev_time = time.time()
fps_smooth = 0.0

# ក្នុង loop
current_time = time.time()
dt = current_time - prev_time
prev_time = current_time
fps = 1.0 / dt if dt > 0 else 0.0
fps_smooth = 0.9 * fps_smooth + 0.1 * fps  # moving average
```

ឬប្រើ `results[0].speed["inference"]` ដើម្បីវាស់តែ inference។

### 21.7 បញ្ហា និងដំណោះស្រាយ

| បញ្ហា | មូលហេតុ | ដំណោះស្រាយ |
|---|---|---|
| `ModuleNotFoundError: ultralytics` | មិនទាន់ install | `pip install ultralytics opencv-python` |
| `Failed to access webcam` | camera ត្រូវបានប្រើដោយ app ផ្សេង ឬ index ខុស | បិទ app ផ្សេង; សាកល្បង index `1` |
| Model download យឺត/បរាជ័យ | គ្មាន internet ឬ firewall | ទាញ file `.pt` ដោយដៃ ឬប្រើ offline cache |
| FPS ខ្ពស់ខុសធម្មតា | `prev_time = 0` | កំណត់ `prev_time = time.time()` មុន loop |
| Mask មិនច្បាស់ | mask resolution ទាប | ប្រើ `retina_masks=True` |
| `Segment26` error | package ចាស់ | `pip install -U ultralytics` |
| យឺតលើ CPU | គ្មាន GPU | បន្ថយ `imgsz`, ប្រើ `yolo26n-seg` |
| រកវត្ថុតូចមិនឃើញ | `conf=0.5` តឹង ឬ `imgsz=640` តូច | បន្ថយ `conf`, បង្កើន `imgsz` |

### 21.8 ការពិនិត្យ file ផ្សេងទៀតក្នុង folder

| File | Model | ការងារ | ចំណាំ |
|---|---|---|---|
| `Lab Exercise1 Live Webcam Segmentation using YOLO.py` | `yolo26s-seg.pt` | Instance segmentation | ឯកសារយោងសំខាន់ |
| `Lab_Exercise2_Live_Webcam_Segmentation_using_YOLO_Object_Counter.py` | `yolo26s-seg.pt` | Segmentation + រាប់វត្ថុ | `len(results[0].boxes)` |
| `Lab Exercise3 Real-Time Human Pose Estimation.py` | `yolo26n-pose.pt` | Pose estimation | keypoints |
| `Lab Exercise4 Display Keypoint Coordinates.py` | `yolo26n-pose.pt` | បង្ហាញកូអរដោនេ keypoint | គូរចំណុចច្រមុះ (nose) |
| `Lab Exercise1 Downloading and Loading the YOLO Model.py` | `yolo26s.pt` | បង្ហាញ model info | មាន print ចាស់ខុស |

> ⚠️ **កំហុសតូចក្នុង file ទី ៥៖** វា load `yolo26s.pt` ប៉ុន្តែ print ថា `YOLOv8 MODEL SUMMARY` និង `yolov8x.pt`។ នេះជា **label ចាស់** ដែលមិនបានកែ មិនមែនជា model ពិតទេ។ បើចង់ផ្ទៀងផ្ទាត់ សូមប្រើ៖

```python
model = YOLO("yolo26s.pt")
model.info()
print(model.names)
```

### 21.9 ការពិសោធន៍ដែលអ្នកអាចធ្វើ

1. ប្តូរ `conf` ពី `0.5` ទៅ `0.25` និង `0.8` — មើលភាពខុសគ្នា។
2. បន្ថែម `imgsz=1280` — មើលវត្ថុតូច និង FPS។
3. ប្តូរទៅ `yolo26n-seg.pt` — ប្រៀបធៀបល្បឿន។
4. បន្ថែម `retina_masks=True` — mask មើលទៅច្បាស់ជាង។
5. បង្ហាញ `results[0].speed` — ដឹងពេល preprocess/inference/postprocess។
6. រាប់វត្ថុតាម class — ប្រើ `Counter`។

```python
from collections import Counter

names = [r.names[int(c)] for c in r.boxes.cls]
counts = Counter(names)
print(counts)
```

### 21.10 ការប្រៀបធៀប `model.predict()` និង `model(frame)`

ក្នុង file ទី ២ គេសរសេរ៖

```python
results = model(frame, conf=0.5)
```

វាស្មើនឹង៖

```python
results = model.predict(source=frame, conf=0.5)
```

ទាំងពីរត្រឡប់ `list[Results]`។ ភាពខុសគ្នាគឺគ្រាន់តែជា syntax។

---

## 22. គុណសម្បត្តិ និងគុណវិបត្តិ

### 22.1 គុណសម្បត្តិ

| គុណសម្បត្តិ | ការពន្យល់ |
|---|---|
| **ល្បឿន** | Single forward pass; សមស្រប real-time video/webcam |
| **End-to-End** | បណ្តាញតែមួយ, train តែម្តង |
| **Global Context** | ឃើញរូបភាពទាំងមូល → false positive លើ background តិច |
| **Generalization** | រៀនលក្ខណៈទូទៅបានល្អ |
| **Multi-task** | Detection, segmentation, pose, OBB, classification |
| **Ecosystem** | ONNX, TensorRT, OpenVINO, CoreML, TFLite, … |
| **សាមញ្ញប្រើ** | API តែប៉ុន្មានបន្ទាត់ |
| **Community** | Documentation និង model ច្រើន |

### 22.2 គុណវិបត្តិ

| គុណវិបត្តិ | ការពន្យល់ |
|---|---|
| **វត្ថុតូច** | ពិបាករកវត្ថុតូច ជាពិសេសពេល letterbox បន្ថយ resolution |
| **វត្ថុជាប់គ្នា** | Occlusion និងវត្ថុជាប់គ្នាច្រើនអាចធ្វើឱ្យខកខាន |
| **Localization** | ប្រអប់អាចមាន localization error |
| **NMS** | បន្ថែម latency និងភាពស្មុគស្មាញពេល export |
| **Domain Shift** | ធ្លាក់ចុះបើទិន្នន័យខុសពី training |
| **Class Imbalance** | Class តិចអាចរៀនមិនល្អ |
| **Data-hungry** | ត្រូវការទិន្នន័យច្រើនសម្រាប់ custom class |
| **Mask Quality** | Mask អាចមិនលម្អិតនៅគែម |
| **License** | AGPL-3.0 សម្រាប់ open-source; ត្រូវការ Enterprise License សម្រាប់ករណីខ្លះ |
| **Benchmark** | លេខ COCO មិនធានាលើ dataset ពិតរបស់អ្នក |

> 📌 ក្នុងរបាយការណ៍ គួរបែងចែកគុណវិបត្តិជា **គុណវិបត្តិនៃ architecture** (ឧ. វត្ថុតូច) និង **គុណវិបត្តិនៃការអនុវត្ត** (ឧ. NMS, latency, license)។

### 22.3 តារាងសង្ខេបតាមការប្រើប្រាស់

| ការប្រើប្រាស់ | YOLO សមស្រប? | ហេតុផល |
|---|---|---|
| Webcam real-time | ✅ | លឿន |
| រាប់មនុស្ស/រថយន្ត | ✅ | Detection ល្អ |
| វេជ្ជសាស្ត្រ (វត្ថុតូច) | ⚠️ | ត្រូវការ resolution ខ្ពស់ និង dataset ល្អ |
| វត្ថុតូចបំផុត (កោសិកា) | ⚠️ | អាចត្រូវការ model ពិសេស |
| Segmentation រូបរាង | ✅ | `-seg` model |
| វត្ថុគ្មានក្នុង COCO | ✅ (train ឡើងវិញ) | ត្រូវការ dataset ផ្ទាល់ខ្លួន |
| Open-vocabulary | ⚠️ | ត្រូវការ YOLOE/YOLO-World |

---

## 23. របៀបប្រើឯកសារនេះសម្រាប់ Assignment

### 23.1 រចនាសម្ព័ន្ធរបាយការណ៍ដែលគួរសរសេរ

1. **ចំណងជើង និងអរូបី** — បញ្ជាក់ថាសិក្សា YOLO architecture និងអនុវត្ត YOLO26s-seg។
2. **ការណែនាំ** — បញ្ហា object detection, គោលបំណង, វិសាលភាព។
3. **មូលដ្ឋានទ្រឹស្តី** — one-stage vs two-stage, IoU, mAP, NMS។
4. **YOLO Architecture** — Input, Backbone, Neck, Head, Post-process (យោងផ្នែក ៦–១៧)។
5. **ការវិវត្តន៍** — YOLOv1 → YOLO26; បញ្ជាក់ version-specific។
6. **YOLO26** — dual head, DFL-free, training recipe, segmentation។
7. **YOLO27 (preview)** — ពន្យល់ថាជា preview, មិនទាន់មាន weights។
8. **ការអនុវត្ត** — ពន្យល់កូដ, preprocessing, inference, results, FPS។
9. **លទ្ធផលពិសោធន៍** — រូបភាព, FPS, conf thresholds, ការសង្កេត។
10. **ការពិភាក្សា** — គុណសម្បត្តិ/គុណវិបត្តិ, ដែនកំណត់។
11. **សេចក្តីសន្និដ្ឋាន** — អ្វីដែលបានរៀន និងការងារបន្ត។
12. **References** — ប្រើទម្រង់ស្របគ្នា (IEEE ឬ APA)។

### 23.2 អ្វីដែលត្រូវដកស្រង់ និងអ្វីដែលមិនត្រូវ

| គួរដកស្រង់ | មិនគួរអះអាង |
|---|---|
| លេខ mAP ពី Ultralytics Docs | «YOLO ត្រឹមត្រូវ 100%» |
| ក្រដាស YOLOv1 អំពី 45 FPS | «YOLO លឿនជាងគេគ្រប់កាល» |
| YOLO26 paper អំពី dual head | «YOLO គ្រប់ version មាន dual head» |
| YOLO27 preview ថា «preliminary» | «YOLO27 ដំណើរការហើយ» |
| លទ្ធផលពិសោធន៍ផ្ទាល់ខ្លួន | លទ្ធផលដែលមិនបានវាស់ |

### 23.3 សំណួរ Viva ដែលអាចសួរ (និងចម្លើយខ្លី)

**Q1៖ ហេតុអ្វី YOLO លឿន?**
A៖ ព្រោះវាធ្វើ detection ក្នុង single forward pass ដោយគ្មាន region proposal stage ដាច់ដោយឡែក។

**Q2៖ Backbone ធ្វើអ្វី?**
A៖ ស្រង់លក្ខណៈពីរូបភាព (edges, textures, shapes) នៅកម្រិតផ្សេងៗ។

**Q3៖ Neck ធ្វើអ្វី?**
A៖ រួមបញ្ចូល feature ពីច្រើនកម្រិត (FPN/PAN) ដើម្បីឱ្យ head មានទាំង semantic និង resolution។

**Q4៖ Head ធ្វើអ្វី?**
A៖ បញ្ចេញ box, class, confidence និង mask/keypoints តាម task។

**Q5៖ NMS ជាអ្វី?**
A៖ វិធីលុបប្រអប់ស្ទួនដោយរក្សាប្រអប់ដែលមានពិន្ទុខ្ពស់បំផុត។

**Q6៖ ហេតុអ្វី YOLO26 ដក DFL?**
A៖ ដើម្បីធ្វើឱ្យ head ស្រាល និងមាន range គ្មានកំណត់ ខណៈ training recipe ថ្មីរក្សាភាពជាក់លាក់។

**Q7៖ Detection និង instance segmentation ខុសគ្នាយ៉ាងណា?**
A៖ Detection ផ្តល់ box; instance segmentation ផ្តល់ mask ដាច់ដោយឡែកសម្រាប់វត្ថុនីមួយៗបន្ថែមលើ box។

**Q8៖ តើកូដប្រើ YOLO version ណា?**
A៖ YOLO26s-seg (`yolo26s-seg.pt`) សម្រាប់ instance segmentation។

**Q9៖ YOLO27 ជាអ្វី?**
A៖ ជា preview នៃជំនាន់បន្ទាប់ (ដើមឆ្នាំ 2027) ដែលមាន CNN សម្រាប់ N/S និង query-based សម្រាប់ M/L; មិនទាន់មាន weights។

**Q10៖ ហេតុអ្វី letterbox សំខាន់?**
A៖ ដើម្បីរក្សាសមាមាត្ររូបភាព និងការពារការខូចរូបរាងវត្ថុ ខណៈបំពេញ input ទំហំកំណត់។

### 23.4 កំហុសសរសេរដែលគួរជៀសវាង

1. និយាយថា «YOLO មាន architecture តែមួយ»។
2. ប្រើ «YOLOv26» ជំនួស «YOLO26» ដោយមិនបញ្ជាក់។
3. យកលេខ benchmark របស់ YOLO26 ទៅនិយាយថាជារបស់ YOLO27។
4. និយាយថា NMS «បាត់» ទាំងស្រុងក្នុង YOLO26។
5. ភ្ជាប់ «Segmentation» ក្នុងឈ្មោះ file ទៅ semantic segmentation។
6. មិនដកស្រង់ប្រភពសម្រាប់លេខ mAP/FPS។
7. ប្រៀបធៀប FPS រវាង hardware ខុសគ្នាដោយមិនបញ្ជាក់។

---

## 24. Glossary — វាក្យសព្ទ

| ពាក្យ | អត្ថន័យខ្មែរ |
|---|---|
| **Anchor** | ប្រអប់គំរូដែលកំណត់ជាមុន |
| **Anchor-free** | មិនប្រើ anchor |
| **Backbone** | បណ្តាញស្រង់លក្ខណៈ |
| **Batch** | ក្រុមទិន្នន័យដែលដំណើរការជាមួយគ្នា |
| **Bounding Box** | ប្រអប់ព័ទ្ធជុំវិញវត្ថុ |
| **Channel** | ជាន់នៃ feature (ឧ. RGB មាន 3) |
| **Class** | ថ្នាក់/ប្រភេទវត្ថុ |
| **Confidence** | ពិន្ទុជឿជាក់ |
| **Convolution** | ប្រតិបត្តិការស្រង់លក្ខណៈដោយ kernel |
| **DFL** | Distribution Focal Loss |
| **Downsampling** | ការបន្ថយទំហំ feature map |
| **Epoch** | ការឆ្លងកាត់ dataset ពេញមួយដង |
| **Feature Map** | ផែនទីលក្ខណៈដែលបានពី convolution |
| **FPN** | Feature Pyramid Network |
| **Ground Truth** | ទិន្នន័យពិតដែលបាន annotate |
| **Head** | ផ្នែកទស្សន៍ទាយចុងក្រោយ |
| **Inference** | ការដំណើរការ model ដើម្បីទស្សន៍ទាយ |
| **Instance Segmentation** | ការបែងចែកវត្ថុនីមួយៗដោយ mask |
| **IoU** | ភាពត្រួតគ្នារវាងប្រអប់ពីរ |
| **Label Assignment** | ការភ្ជាប់ prediction ទៅ ground truth |
| **Letterbox** | Resize + padding ដោយរក្សាសមាមាត្រ |
| **Logits** | តម្លៃដើមមុន softmax/sigmoid |
| **mAP** | Mean Average Precision |
| **Mask** | រូបរាង pixel របស់វត្ថុ |
| **Neck** | ផ្នែករួមបញ្ចូលលក្ខណៈ |
| **NMS** | Non-Maximum Suppression |
| **Objectness** | ពិន្ទុថាមានវត្ថុ ឬអត់ |
| **Occlusion** | វត្ថុមួយបាំងវត្ថុមួយទៀត |
| **Overfitting** | Model រៀន dataset training ខ្លាំងពេក |
| **PAN** | Path Aggregation Network |
| **Precision** | ភាពត្រឹមត្រូវនៃការរកឃើញ |
| **Prototype** | Mask គំរូដែលប្រើរួមគ្នា |
| **Recall** | សមត្ថភាពរកឃើញវត្ថុទាំងអស់ |
| **Receptive Field** | តំបន់រូបភាពដែល neuron មួយឃើញ |
| **Residual** | Skip connection ដើម្បីរក្សាព័ត៌មាន |
| **Semantic Segmentation** | ការដាក់ class ឱ្យគ្រប់ pixel |
| **Stride** | ជំហានរអិលរបស់ kernel |
| **Tensor** | អារេពហុវិមាត្រ |
| **Threshold** | កម្រិតកាត់ |
| **Training** | ការបង្រៀន model ដោយទិន្នន័យ |
| **Transfer Learning** | ការប្រើ model ដែល train រួច |
| **YOLO** | You Only Look Once |

---

## 25. References

> ការចូលមើលគេហទំព័រទាំងអស់៖ ថ្ងៃទី 13 ខែធ្នូ ឆ្នាំ 2026។

### Research Papers

1. Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. (2016). *You Only Look Once: Unified, Real-Time Object Detection.* CVPR. [arXiv:1506.02640](https://arxiv.org/abs/1506.02640)
2. Redmon, J., & Farhadi, A. (2017). *YOLO9000: Better, Faster, Stronger.* CVPR. [arXiv:1612.08242](https://arxiv.org/abs/1612.08242)
3. Redmon, J., & Farhadi, A. (2018). *YOLOv3: An Incremental Improvement.* [arXiv:1804.02767](https://arxiv.org/abs/1804.02767)
4. Bochkovskiy, A., Wang, C.-Y., & Liao, H.-Y. M. (2020). *YOLOv4: Optimal Speed and Accuracy of Object Detection.* [arXiv:2004.10934](https://arxiv.org/abs/2004.10934)
5. Wang, C.-Y., Bochkovskiy, A., & Liao, H.-Y. M. (2022). *YOLOv7: Trainable Bag-of-Freebies Sets New State-of-the-Art for Real-Time Object Detectors.* [arXiv:2207.02696](https://arxiv.org/abs/2207.02696)
6. Li, C., et al. (2022). *YOLOv6: A Single-Stage Object Detection Framework for Industrial Applications.* [arXiv:2209.02976](https://arxiv.org/abs/2209.02976)
7. Wang, C.-Y., Yeh, I.-H., & Liao, H.-Y. M. (2024). *YOLOv9: Learning What You Want to Learn Using Programmable Gradient Information.* [arXiv:2402.13616](https://arxiv.org/abs/2402.13616)
8. Wang, A., Chen, H., Liu, L., Chen, K., Lin, Z., Han, J., & Ding, G. (2024). *YOLOv10: Real-Time End-to-End Object Detection.* NeurIPS. [arXiv:2405.14458](https://arxiv.org/abs/2405.14458)
9. Tian, Y., Ye, Q., & Doermann, D. (2025). *YOLOv12: Attention-Centric Real-Time Object Detectors.* [arXiv:2502.12524](https://arxiv.org/abs/2502.12524)
10. Jocher, G., Qiu, J., Liu, M., Lyu, S., Akyon, F. C., & Kalfaoglu, M. E. (2026). *Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models.* [arXiv:2606.03748](https://arxiv.org/abs/2606.03748)

### Ultralytics Documentation

11. Ultralytics. *YOLO26.* [https://docs.ultralytics.com/models/yolo26/](https://docs.ultralytics.com/models/yolo26/)
12. Ultralytics. *YOLO27 (preview).* [https://docs.ultralytics.com/models/yolo27/](https://docs.ultralytics.com/models/yolo27/)
13. Ultralytics. *YOLO11.* [https://docs.ultralytics.com/models/yolo11/](https://docs.ultralytics.com/models/yolo11/)
14. Ultralytics. *YOLOv8.* [https://docs.ultralytics.com/models/yolov8/](https://docs.ultralytics.com/models/yolov8/)
15. Ultralytics. *Models Supported by Ultralytics.* [https://docs.ultralytics.com/models/](https://docs.ultralytics.com/models/)
16. Ultralytics. *Instance Segmentation with Ultralytics YOLO.* [https://docs.ultralytics.com/tasks/segment/](https://docs.ultralytics.com/tasks/segment/)
17. Ultralytics. *YOLO Performance Metrics.* [https://docs.ultralytics.com/guides/yolo-performance-metrics/](https://docs.ultralytics.com/guides/yolo-performance-metrics/)

### Code and Configuration

18. Ultralytics GitHub. [https://github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)
19. `yolo26.yaml`: [https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/26/yolo26.yaml](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/26/yolo26.yaml)
20. `yolo26-seg.yaml`: [https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/26/yolo26-seg.yaml](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/26/yolo26-seg.yaml)

### Datasets and Background

21. Lin, T.-Y., et al. (2014). *Microsoft COCO: Common Objects in Context.* [https://cocodataset.org/](https://cocodataset.org/)
22. Bolya, D., Zhou, C., Xiao, F., & Lee, Y. J. (2019). *YOLACT: Real-Time Instance Segmentation.* [arXiv:1904.02689](https://arxiv.org/abs/1904.02689)
23. Feng, C., et al. (2021). *TOOD: Task-aligned One-stage Object Detection.* [arXiv:2108.07755](https://arxiv.org/abs/2108.07755)
24. Li, X., et al. (2020). *Generalized Focal Loss.* [arXiv:2006.04388](https://arxiv.org/abs/2006.04388)
25. Tian, Z., Shen, C., Chen, H., & He, T. (2019). *FCOS: Fully Convolutional One-Stage Object Detection.* [arXiv:1904.01355](https://arxiv.org/abs/1904.01355)
26. Carion, N., et al. (2020). *End-to-End Object Detection with Transformers.* [arXiv:2005.12872](https://arxiv.org/abs/2005.12872)

---

## Appendix A — Formula Sheet

### A.1 Convolution

```text
O = floor((I + 2P − K) / S) + 1

Params = K × K × C_in × C_out + C_out
FLOPs ≈ H_out × W_out × K × K × C_in × C_out
```

### A.2 Letterbox

```text
scale = min(target_W / W, target_H / H)
new_W = round(W × scale)
new_H = round(H × scale)
pad_x = (target_W − new_W) / 2
pad_y = (target_H − new_H) / 2
```

### A.3 IoU

```text
IoU = intersection_area / union_area
union_area = area_A + area_B − intersection_area
```

### A.4 Precision / Recall / F1

```text
Precision = TP / (TP + FP)
Recall    = TP / (TP + FN)
F1        = 2 × (Precision × Recall) / (Precision + Recall)
```

### A.5 Sigmoid / Softmax

```text
sigmoid(z) = 1 / (1 + e^(−z))

softmax(z_i) = e^(z_i) / Σ_j e^(z_j)
```

### A.6 Anchor Decode

```text
bx = sigmoid(tx) + cx
by = sigmoid(ty) + cy
bw = pw × exp(tw)
bh = ph × exp(th)
```

### A.7 Anchor-free Decode

```text
x1 = cx − left
y1 = cy − top
x2 = cx + right
y2 = cy + bottom
```

### A.8 DFL

```text
d = Σ_{i=0}^{K−1} i × softmax(z)_i
```

### A.9 ចំនួន Prediction នៅ 640

```text
80×80 + 40×40 + 20×20 = 6,400 + 1,600 + 400 = 8,400
```

### A.10 Output Channels

```text
Detection: 4 + nc
Segmentation: 4 + nc + 32 (mask coefficients)
```

---

## Appendix B — Command Cheatsheet

### B.1 ដំឡើង

```bash
pip install ultralytics opencv-python
```

### B.2 ពិនិត្យ version

```bash
yolo checks
python -c "import ultralytics; print(ultralytics.__version__)"
```

### B.3 រត់កូដរបស់លោកគ្រូ

```bash
python "Lab Exercise1 Live Webcam Segmentation using YOLO.py"
```

### B.4 Predict លើរូបភាព

```bash
yolo predict model=yolo26s-seg.pt source=image.jpg conf=0.5
```

### B.5 Predict លើវីដេអូ

```bash
yolo predict model=yolo26s-seg.pt source=video.mp4 conf=0.5
```

### B.6 Train លើ Dataset ផ្ទាល់ខ្លួន

```bash
yolo segment train model=yolo26s-seg.pt data=custom.yaml epochs=100 imgsz=640
```

### B.7 Validate

```bash
yolo segment val model=yolo26s-seg.pt data=custom.yaml
```

### B.8 Export

```bash
yolo export model=yolo26s-seg.pt format=onnx
yolo export model=yolo26s-seg.pt format=engine
```

### B.9 Python ខ្លី

```python
from ultralytics import YOLO

model = YOLO("yolo26s-seg.pt")
model.info()
results = model("image.jpg", conf=0.5)

r = results[0]
print(r.boxes.xyxy)
print(r.boxes.conf)
print(r.masks.data.shape if r.masks is not None else "no masks")
```

### B.10 ចំណាំសម្រាប់ Windows

- ប្រើ `cv2.CAP_DSHOW` ដើម្បីបើក camera លឿនជាង។
- បើ path មាន space ត្រូវដាក់សញ្ញាក្បៀស `"..."`។
- បើ GPU មានបញ្ហា សាកល្បង `device="cpu"` ដើម្បីផ្ទៀងផ្ទាត់។

---

## ឯកសារនេះត្រូវបានពិនិត្យ

| ចំណុច | ស្ថានភាព |
|---|---|
| អាន file Python យោងរួច | ✅ |
| កំណត់ YOLO version ក្នុងកូដ | ✅ YOLO26s-seg |
| បែងចែកទ្រឹស្តី និងការអនុវត្ត | ✅ |
| ពន្យល់ version-specific | ✅ |
| មាន diagrams | ✅ Mermaid |
| មានតារាង | ✅ |
| មាន references | ✅ |
| មិនកែ file Python ដើម | ✅ |
| បញ្ជាក់ស្ថានភាព YOLO27 | ✅ Preview, គ្មាន weights |

> **ចំណាំចុងក្រោយ៖** បើអ្នកចង់បន្ថែមលទ្ធផលពិសោធន៍ផ្ទាល់ខ្លួន (FPS, ចំនួនវត្ថុ, ការប្រៀបធៀប `conf`) សូមរត់កូដលើម៉ាស៊ីនរបស់អ្នក ហើយកត់ត្រា hardware និង `imgsz` ឱ្យច្បាស់។ លទ្ធផលពិសោធន៍ផ្ទាល់ខ្លួននឹងធ្វើឱ្យរបាយការណ៍របស់អ្នកមានទម្ងន់ជាងការដកស្រង់លេខពីអ្នកដទៃ។


