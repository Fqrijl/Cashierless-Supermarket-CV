# Referensi Literatur Ilmiah & Sintesis Penelitian Terdahulu

Seluruh **21 referensi** berikut telah diverifikasi dari sumber publikasi resmi (IEEE, CVF, Springer, Science China Information Sciences, arXiv, dan dokumentasi resmi).

---

## 1. Tabel Referensi Terverifikasi (21 Referensi Utama)

| ID | Penulis | Tahun | Judul | Venue | DOI / URL Terverifikasi | Relevansi terhadap Penelitian |
| :--- | :--- | :---: | :--- | :--- | :--- | :--- |
| **R1** | LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. | 1998 | Gradient-Based Learning Applied to Document Recognition | *Proceedings of the IEEE*, 86(11), 2278–2324 | https://doi.org/10.1109/5.726791 | Landasan teoretis arsitektur Convolutional Neural Network (CNN/LeNet-5), konvolusi bobot bersama (*shared weights*), dan *pooling*. |
| **R2** | Krizhevsky, A., Sutskever, I., & Hinton, G. E. | 2012 | ImageNet Classification with Deep Convolutional Neural Networks | *Advances in Neural Information Processing Systems (NIPS)*, 25, 1097–1105 *(Cetak ulang jurnal: Communications of the ACM, 2017, 60(6), 84–90)* | https://papers.nips.cc/paper/4824-imagenet-classification-with-deep-convolutional-neural-networks.pdf | Tonggak Deep CNN modern (AlexNet) dengan ReLU, Dropout, dan akselerasi GPU. |
| **R3** | He, K., Zhang, X., Ren, S., & Sun, J. | 2016 | Deep Residual Learning for Image Recognition | *IEEE CVPR*, pp. 770–778 | https://doi.org/10.1109/CVPR.2016.90 | Fondasi *residual connections* (ResNet) untuk mengatasi *degradation problem* pada jaringan dalam dan *backbone* 3D-CNN (R3D/R(2+1)D). |
| **R4** | Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. | 2016 | You Only Look Once: Unified, Real-Time Object Detection | *IEEE CVPR*, pp. 779–788 | https://doi.org/10.1109/CVPR.2016.91 | Landasan paradigma deteksi objek *one-stage* (YOLOv1) secara *real-time*. |
| **R5** | Jocher, G., Chaurasia, A., & Qiu, J. | 2023 | Ultralytics YOLOv8 (Version 8.0.0) [Computer software] | Ultralytics / GitHub | https://github.com/ultralytics/ultralytics | Referensi perangkat lunak resmi arsitektur *anchor-free* YOLOv8. |
| **R6** | Jocher, G., & Qiu, J. | 2024 | Ultralytics YOLO11 (Version 11.0.0) [Computer software] | Ultralytics / GitHub | https://github.com/ultralytics/ultralytics | Referensi perangkat lunak resmi arsitektur YOLO11 untuk deteksi produk dan pelacakan terintegrasi. |
| **R7** | Khanam, R., & Hussain, M. | 2024 | YOLOv11: An Overview of the Key Architectural Enhancements | *arXiv preprint arXiv:2410.17725* | https://doi.org/10.48550/arXiv.2410.17725 | Analisis arsitektural blok C3k2, SPPF, dan C2PSA (*Parallel Spatial Attention*) pada YOLO11. |
| **R8** | Zhang, Y., Sun, P., Jiang, Y., Yu, D., Weng, F., Yuan, Z., Luo, P., Liu, W., & Wang, X. | 2022 | ByteTrack: Multi-Object Tracking by Associating Every Detection Box | *ECCV 2022* (LNCS, Vol. 13661, pp. 1–21), Springer | https://doi.org/10.1007/978-3-031-20047-2_1 | Algoritma MOT yang mengasosiasikan seluruh kotak deteksi (termasuk skor kepercayaan rendah) guna meminimalkan *ID switch*. |
| **R9** | Aharon, N., Orfaig, R., & Bobrovsky, B.-Z. | 2022 | BoT-SORT: Robust Associations Multi-Pedestrian Tracking | *arXiv preprint arXiv:2206.14651* | https://doi.org/10.48550/arXiv.2206.14651 | Pelacak MOT dengan *Camera Motion Compensation* (CMC) dan Kalman Filter presisi tinggi. |
| **R10** | Tran, D., Wang, H., Torresani, L., Ray, J., LeCun, Y., & Paluri, M. | 2018 | A Closer Look at Spatiotemporal Convolutions for Action Recognition | *IEEE/CVF CVPR*, pp. 6450–6459 | https://doi.org/10.1109/CVPR.2018.00675 | Fondasi arsitektur R3D dan faktorisasi konvolusi spasial-temporal R(2+1)D untuk pengenalan aksi video (`take`, `put`, `touch`). |
| **R11** | Feichtenhofer, C., Fan, H., Malik, J., & He, K. | 2019 | SlowFast Networks for Video Recognition | *IEEE/CVF ICCV*, pp. 6201–6210 | https://doi.org/10.1109/ICCV.2019.00630 | Arsitektur dua jalur (*Slow* + *Fast*) untuk dinamika gerak cepat tangan–produk; salah satu *baseline* RetailAction. |
| **R12** | Kondratyuk, D., Yuan, L., Li, Y., Zhang, L., Tan, M., Brown, M., & Gong, B. | 2021 | MoViNets: Mobile Video Networks for Efficient Video Recognition | *IEEE/CVF CVPR*, pp. 16015–16025 | https://doi.org/10.1109/CVPR46437.2021.01576 | Arsitektur 3D-CNN ringan dengan *Stream Buffers*; meraih $\text{mAP}_t = 60.9$ pada *baseline* RetailAction. |
| **R13** | Wei, X.-S., Cui, Q., Yang, L., Wang, P., & Liu, L. | 2019 | RPC: A Large-Scale Retail Product Checkout Dataset | *arXiv preprint arXiv:1901.07249* | https://doi.org/10.48550/arXiv.1901.07249 | Publikasi awal dataset Retail Product Checkout (RPC), 200 SKU, 83.739 citra. |
| **R14** | Wei, X.-S., Cui, Q., Yang, L., Wang, P., Liu, L., & Yang, J. | 2022 | RPC: A Large-Scale and Fine-Grained Retail Product Checkout Dataset | *Science China Information Sciences*, 65(9), Article 197101 | https://doi.org/10.1007/s11432-022-3513-y | Versi jurnal *peer-reviewed* dari dataset RPC terkait *domain gap* dan oklusi *Automatic Checkout*. |
| **R15** | Mazzini, D., Raimondi, A., Abbate, B., Fischetti, D., & Woollard, D. | 2025 | RetailAction: Dataset for Multi-View Spatio-Temporal Localization of Human-Object Interactions in Retail | *IEEE/CVF ICCV Workshops* (Retail Vision Workshop), pp. 2400–2408 | https://openaccess.thecvf.com/content/ICCV2025W/RetailVision/html/Mazzini_RetailAction_Dataset_for_Multi-View_Spatio-Temporal_Localization_of_Human-Object_Interactions_in_Retail_ICCVW_2025_paper.html | Rujukan utama dataset RetailAction (`take`, `put`, `touch`), 21.000 sampel multi-view, 41 jam video, 10 toko. |
| **R16** | Singh, B., Marks, T. K., Jones, M. J., Tuzel, O., & Shao, M. | 2016 | A Multi-Stream Bi-Directional Recurrent Neural Network for Fine-Grained Action Detection | *IEEE CVPR*, pp. 1961–1970 | https://doi.org/10.1109/CVPR.2016.216 | Memperkenalkan *MERL Shopping Dataset* (106 video *overhead*, 5 aksi rak) dan Bi-RNN multi-aliran. |
| **R17** | Goldman, E., Herzig, R., Eisenschtat, A., Ratzon, O., Levi, I., Goldberger, J., & Hassner, T. | 2019 | Precise Detection in Densely Packed Scenes | *IEEE/CVF CVPR*, pp. 5222–5231 | https://doi.org/10.1109/CVPR.2019.00537 | Dataset *SKU-110K* untuk deteksi rak sangat padat dengan *Soft-IoU* & *EM-Merger*. |
| **R18** | Lin, T.-Y., Goyal, P., Girshick, R., He, K., & Dollár, P. | 2017 | Focal Loss for Dense Object Detection | *IEEE ICCV*, pp. 2999–3007 | https://doi.org/10.1109/ICCV.2017.324 | Fungsi kerugian *Focal Loss* untuk mengatasi *extreme class imbalance* pada `take` vs `put`/`touch`. |
| **R19** | Wei, Y., Tran, S. N., Xu, S., Kang, B. H., & Springer, M. G. | 2020 | Deep Learning for Retail Product Recognition: Challenges and Techniques | *Computational Intelligence and Neuroscience*, 2020, Article 8875910 | https://doi.org/10.1155/2020/8875910 | Survei tantangan pengenalan produk ritel dan metode *deep learning*. |
| **R20** | Shoman, M., Aboah, A., Morehead, A., Duan, Y., Daud, A., & Adu-Gyamfi, Y. | 2022 | A Region-Based Deep Learning Approach to Automated Retail Checkout | *IEEE/CVF CVPRW*, pp. 3209–3214 | https://doi.org/10.1109/CVPRW56347.2022.00362 | Implementasi *detect-and-track* (YOLOv5 + DeepSORT) pada *AI City Challenge Track 4*. |
| **R21** | Rukundo, S., Wang, D., Wongnonthawitthaya, F., Sidibé, Y., Kim, M., Su, E., & Zhang, J. | 2025 | A Survey of Challenges and Sensing Technologies in Autonomous Retail Systems | *arXiv preprint arXiv:2503.07997* | https://doi.org/10.48550/arXiv.2503.07997 | Survei arsitektur *autonomous/cashierless retail* (*Just Walk Out*) dan perbandingan visi vs sensor beban/RFID. |

---

## 2. Daftar Pustaka (APA 7th Edition)

Aharon, N., Orfaig, R., & Bobrovsky, B.-Z. (2022). BoT-SORT: Robust associations multi-pedestrian tracking. *arXiv preprint arXiv:2206.14651*. https://doi.org/10.48550/arXiv.2206.14651

Feichtenhofer, C., Fan, H., Malik, J., & He, K. (2019). SlowFast networks for video recognition. In *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)* (pp. 6201–6210). IEEE. https://doi.org/10.1109/ICCV.2019.00630

Goldman, E., Herzig, R., Eisenschtat, A., Ratzon, O., Levi, I., Goldberger, J., & Hassner, T. (2019). Precise detection in densely packed scenes. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 5222–5231). IEEE. https://doi.org/10.1109/CVPR.2019.00537

He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 770–778). IEEE. https://doi.org/10.1109/CVPR.2016.90

Jocher, G., Chaurasia, A., & Qiu, J. (2023). *Ultralytics YOLOv8* (Version 8.0.0) [Computer software]. https://github.com/ultralytics/ultralytics

Jocher, G., & Qiu, J. (2024). *Ultralytics YOLO11* (Version 11.0.0) [Computer software]. https://github.com/ultralytics/ultralytics

Khanam, R., & Hussain, M. (2024). YOLOv11: An overview of the key architectural enhancements. *arXiv preprint arXiv:2410.17725*. https://doi.org/10.48550/arXiv.2410.17725

Kondratyuk, D., Yuan, L., Li, Y., Zhang, L., Tan, M., Brown, M., & Gong, B. (2021). MoViNets: Mobile video networks for efficient video recognition. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 16015–16025). IEEE. https://doi.org/10.1109/CVPR46437.2021.01576

Krizhevsky, A., Sutskever, I., & Hinton, G. E. (2012). ImageNet classification with deep convolutional neural networks. In F. Pereira, C. J. Burges, L. Bottou, & K. Q. Weinberger (Eds.), *Advances in Neural Information Processing Systems* (Vol. 25, pp. 1097–1105). Curran Associates, Inc. https://papers.nips.cc/paper/4824-imagenet-classification-with-deep-convolutional-neural-networks.pdf

LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-based learning applied to document recognition. *Proceedings of the IEEE*, *86*(11), 2278–2324. https://doi.org/10.1109/5.726791

Lin, T.-Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017). Focal loss for dense object detection. In *Proceedings of the IEEE International Conference on Computer Vision (ICCV)* (pp. 2999–3007). IEEE. https://doi.org/10.1109/ICCV.2017.324

Mazzini, D., Raimondi, A., Abbate, B., Fischetti, D., & Woollard, D. (2025). RetailAction: Dataset for multi-view spatio-temporal localization of human-object interactions in retail. In *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV) Workshops* (pp. 2400–2408). https://openaccess.thecvf.com/content/ICCV2025W/RetailVision/html/Mazzini_RetailAction_Dataset_for_Multi-View_Spatio-Temporal_Localization_of_Human-Object_Interactions_in_Retail_ICCVW_2025_paper.html

Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. (2016). You Only Look Once: Unified, real-time object detection. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 779–788). IEEE. https://doi.org/10.1109/CVPR.2016.91

Rukundo, S., Wang, D., Wongnonthawitthaya, F., Sidibé, Y., Kim, M., Su, E., & Zhang, J. (2025). A survey of challenges and sensing technologies in autonomous retail systems. *arXiv preprint arXiv:2503.07997*. https://doi.org/10.48550/arXiv.2503.07997

Shoman, M., Aboah, A., Morehead, A., Duan, Y., Daud, A., & Adu-Gyamfi, Y. (2022). A region-based deep learning approach to automated retail checkout. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW)* (pp. 3209–3214). IEEE. https://doi.org/10.1109/CVPRW56347.2022.00362

Singh, B., Marks, T. K., Jones, M. J., Tuzel, O., & Shao, M. (2016). A multi-stream bi-directional recurrent neural network for fine-grained action detection. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 1961–1970). IEEE. https://doi.org/10.1109/CVPR.2016.216

Tran, D., Wang, H., Torresani, L., Ray, J., LeCun, Y., & Paluri, M. (2018). A closer look at spatiotemporal convolutions for action recognition. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 6450–6459). IEEE. https://doi.org/10.1109/CVPR.2018.00675

Wei, X.-S., Cui, Q., Yang, L., Wang, P., & Liu, L. (2019). RPC: A large-scale retail product checkout dataset. *arXiv preprint arXiv:1901.07249*. https://doi.org/10.48550/arXiv.1901.07249

Wei, X.-S., Cui, Q., Yang, L., Wang, P., Liu, L., & Yang, J. (2022). RPC: A large-scale and fine-grained retail product checkout dataset. *Science China Information Sciences*, *65*(9), Article 197101. https://doi.org/10.1007/s11432-022-3513-y

Wei, Y., Tran, S. N., Xu, S., Kang, B. H., & Springer, M. G. (2020). Deep learning for retail product recognition: Challenges and techniques. *Computational Intelligence and Neuroscience*, *2020*, Article 8875910. https://doi.org/10.1155/2020/8875910

Zhang, Y., Sun, P., Jiang, Y., Yu, D., Weng, F., Yuan, Z., Luo, P., Liu, W., & Wang, X. (2022). ByteTrack: Multi-object tracking by associating every detection box. In S. Avidan, G. Brostow, M. Cissé, G. M. Farinella, & T. Hassner (Eds.), *Computer Vision – ECCV 2022* (LNCS, Vol. 13661, pp. 1–21). Springer. https://doi.org/10.1007/978-3-031-20047-2_1

---

## 3. Sintesis Penelitian Terdahulu

| No. | Peneliti & Tahun | Dataset & Skala | Metode / Arsitektur | Metrik & Hasil Utama | Keterbatasan / *Research Gap* yang Dijawab Penelitian Ini |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | **Singh et al. (2016)** *(CVPR)* | **MERL Shopping Dataset**: 106 video *overhead* (~2 menit), 5 kelas aksi rak | *Multi-Stream Bi-Directional RNN* | **mAP@mid**: 50,9% – 69,8% | Tidak membedakan hasil transaksi (`take`, `put`, `touch`) dan tanpa deteksi produk atau keranjang virtual. |
| 2 | **Goldman et al. (2019)** *(CVPR)* | **SKU-110K**: Citra rak padat (>150 objek/citra) | RetinaNet + *Soft-IoU* + *EM-Merger* | **AP**: 0,492; **AP.75**: 0,556; **MAE**: 14,522 | Fokus deteksi statis *class-agnostic* tanpa klasifikasi SKU, tracking video, maupun interaksi pelanggan. |
| 3 | **Wei et al. (2019, 2022)** *(arXiv / SCIS)* | **RPC**: 53.739 citra tunggal + 30.000 citra *checkout* (200 SKU) | FPN / Faster R-CNN + *Copy-Paste* + CycleGAN (*Syn+Render*) | **cAcc**: 9,27% (*Syn*), 45,60% (*Render*), **56,68%** (*Syn+Render*) | Berfokus pada meja *checkout* statis, bukan aliran video pengambilan/pengembalian barang dari rak. |
| 4 | **Wei et al. (2020)** *(Comput. Intell. Neurosci.)* | Survei GroZi-120, Grocery Products, SKU-110K, RPC | Tinjauan CNN, detektor, *metric learning*, augmentasi | Analisis taksonomi tantangan pengenalan produk | Hanya meninjau pengenalan produk tanpa integrasi pelacakan dan pengenalan aksi pelanggan. |
| 5 | **Shoman et al. (2022)** *(CVPRW)* | *AI City Challenge 2022 Track 4* | **YOLOv5 + DeepSORT** berbasis ROI | **F1-score**: 0,4400 (Peringkat 4) | Area meja terkontrol dengan DeepSORT klasik dan tanpa klasifikasi `take`/`put`/`touch`. |
| 6 | **Rukundo et al. (2025)** *(arXiv)* | Survei *autonomous/cashierless retail* | Analisis CV, *people tracking*, LiDAR, RFID, *load cells* | Taksonomi 4 pilar & analisis kendala oklusi/biaya | Menyoroti mahalnya ketergantungan perangkat keras sensor rak/RFID; perlunya integrasi visi yang efisien. |
| 7 | **Mazzini et al. (2025)** *(ICCVW)* | **RetailAction**: 21.000 sampel multi-view, 41 jam video, 10 toko (`take`: 97,2%, `put`: ~2%, `touch`: <1%) | DETR multi-view + **MoViNet-A2**, **SlowFast-R101**, **MViT-b**, **ViT** | **MViT-b**: mAP 41,7 ($\text{mAP}_s$ 55,6); **MoViNet-A2**: $\text{mAP}_t$ 60,9 | Fokus lokalisasi interaksi tanpa identifikasi produk/SKU dan tanpa simulasi keranjang belanja virtual *end-to-end*. |
