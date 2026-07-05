# FashionVision AI — Viva Questions & Answers

## A. Project overview

**Q1. What problem does FashionVision AI solve?**
It automates fashion understanding: given a single clothing photo, it identifies the category, style, color, and fabric, generates a natural-language description, recommends matching accessories and a complete outfit, and retrieves visually similar items — the core capabilities behind e-commerce visual search and virtual styling assistants.

**Q2. Why did you not train any model from scratch?**
Training vision models from scratch needs millions of labeled images, large GPU budgets, and weeks of time. Pretrained models (CLIP, BLIP, ResNet50) already encode general visual knowledge; transfer learning and zero-shot inference reuse that knowledge, achieving strong results in a fraction of the compute — which is also the industry-standard approach today.

**Q3. Which models are used, and what does each do?**
- **CLIP (ViT-B/32):** produces image embeddings for similarity search and performs zero-shot classification of category/style/color/fabric/formality via image–text matching.
- **BLIP (base):** generates natural-language captions, which we enrich into fashion descriptions.
- **ResNet50 / EfficientNet-B0:** classical transfer-learning baseline — frozen ImageNet backbone with a new classification head.

## B. Transfer learning

**Q4. Define transfer learning.**
Reusing knowledge learned on a source task (e.g., ImageNet classification over 1.28M images) for a different target task (fashion classification). In practice: load pretrained weights, freeze the feature extractor, and replace/fine-tune only the final layers.

**Q5. What exactly is frozen and what is trainable in your classifier?**
All convolutional layers of ResNet50 are frozen (`requires_grad = False`). Only the new head — Dropout → Linear(2048→256) → ReLU → Dropout → Linear(256→24) — is trainable. Freezing prevents catastrophic forgetting of general features and lets the head train in minutes on CPU.

**Q6. Why do early CNN layers transfer well?**
Early layers learn universal primitives — edges, corners, color blobs, textures — that appear in virtually every visual domain, including clothing. Only the last layers are task-specific.

**Q7. When would you unfreeze more layers (fine-tuning)?**
When the target domain differs strongly from ImageNet or you have enough labeled data. Standard recipe: unfreeze the last block(s), use a learning rate 10–100× smaller than the head's, to adapt high-level features without destroying general ones.

## C. CLIP, Vision Transformers, multimodal learning

**Q8. Explain CLIP's architecture.**
CLIP has two encoders: a Vision Transformer for images and a text Transformer for captions, projected into a shared 512-d embedding space. It was trained contrastively on 400M web image–text pairs: matching pairs are pulled together, mismatched pairs pushed apart (InfoNCE loss with a learned temperature).

**Q9. How does a Vision Transformer process an image?**
The 224×224 image is cut into fixed-size patches (32×32 for ViT-B/32 → 7×7 = 49 patches). Each patch is linearly projected into a token, positional embeddings are added, a [CLS] token is prepended, and the sequence passes through stacked multi-head self-attention layers. The [CLS] output becomes the image representation. Unlike CNNs, self-attention gives a global receptive field from layer one.

**Q10. What is zero-shot classification and how do you use it?**
Classification without any task-specific training. We embed prompt sentences for each candidate label ("a photo of a dress", …) and the image, compute cosine similarity between the image embedding and each label embedding, scale by CLIP's temperature (~100), and softmax into a probability distribution. The top label is the prediction.

**Q11. What is prompt ensembling and why do you use it?**
For each label we average the text embeddings of several templates ("a photo of a {}", "a fashion product photo of a {}", "a photo of a person wearing a {}"). Averaging reduces the variance introduced by any single phrasing and measurably improves zero-shot accuracy (reported in the CLIP paper).

**Q12. What does "multimodal learning" mean in this project?**
Learning a joint representation across modalities. CLIP aligns vision and language in one space (enabling text-driven image classification); BLIP goes further by *generating* language from images. Our final description is a decision-level fusion: BLIP's caption enriched with CLIP's structured attributes.

**Q13. Why can't CLIP generate captions? Why do you need BLIP?**
CLIP contains only encoders — it can score image–text similarity but has no decoder to produce text. BLIP couples a ViT encoder with an autoregressive text decoder trained for captioning, so it can generate fluent sentences token by token.

## D. Embeddings & similarity search

**Q14. What is an image embedding?**
A fixed-length dense vector (here 512-d) summarizing an image's semantic content, produced by a deep encoder. Semantically similar images map to nearby points in the vector space, so geometric distance ≈ visual/semantic similarity.

**Q15. Define cosine similarity. Why cosine and not Euclidean distance?**
cos(a, b) = (a·b)/(‖a‖‖b‖) ∈ [−1, 1]; it measures the angle between vectors, ignoring magnitude. Embedding magnitude often reflects nuisance factors (contrast, saturation) rather than content, so direction is the meaningful signal. Note: after L2-normalization, cosine and Euclidean rankings are equivalent (‖a−b‖² = 2 − 2cos).

**Q16. Why do you L2-normalize the embeddings?**
Unit-length vectors turn cosine similarity into a plain dot product, so scoring a query against the whole gallery is one matrix–vector multiplication `E @ q` — fast, simple, numerically stable.

**Q17. How does your Top-5 retrieval work end-to-end?**
Offline, every gallery image is embedded once and stored in a [N, 512] matrix. Online, the query image is embedded, `scores = E @ q` gives N cosine similarities, `argsort` returns the five highest, and results below a similarity threshold are filtered out before display.

**Q18. Your search is exact/brute-force. How would you scale to millions of images?**
Switch to Approximate Nearest Neighbour search — FAISS (IVF or HNSW indexes), ScaNN, or Annoy — which trade a tiny recall loss for orders-of-magnitude speedups, plus product quantization to compress vectors.

## E. Pipeline & implementation

**Q19. Describe the preprocessing pipeline.**
Load → validate extension (JPG/JPEG/PNG) → convert to RGB (handles RGBA/grayscale) → resize (256 shorter side) → center-crop 224×224 → convert to float tensor scaled to [0,1] → normalize with ImageNet mean/std → add batch dimension. CLIP/BLIP use their own processors with model-specific statistics.

**Q20. Why normalize with ImageNet mean and std?**
The pretrained weights were optimized on inputs with that exact distribution; feeding differently scaled inputs shifts every activation and degrades accuracy. Inference preprocessing must match training preprocessing.

**Q21. How is the accessory recommendation generated? Is it learned?**
It is a knowledge-based (rule) system driven by learned perception: CLIP predicts the attributes, then stylist rules — color-harmony palettes, formality-matched accessory sets, seasonal extras — map attributes to items, each with a natural-language reason. A learned recommender would need large user-interaction data; the hybrid is explainable and needs zero training.

**Q22. How does Streamlit avoid reloading the models on every interaction?**
`@st.cache_resource` memoizes the loader functions, so CLIP/BLIP/ResNet load once per server process; reruns triggered by widget changes reuse the cached objects.

## F. Datasets & evaluation

**Q23. Which datasets are used and how?**
The Fashion Product Images Dataset (Kaggle, ~44k products) and/or DeepFashion. We sample ~200 images locally as the retrieval gallery — no training, only embedding extraction — and keep their category labels for retrieval evaluation.

**Q24. How is Top-K retrieval accuracy computed?**
Leave-one-out over the labeled gallery: each image acts as a query, its K nearest neighbours (self excluded) are retrieved, and it counts as a hit if any neighbour shares the query's category label. We report K = 1, 3, 5.

**Q25. What do the classification confidence values mean?**
They are softmax probabilities over the candidate label set for that attribute (relative confidence among the listed options), not calibrated absolute probabilities. A 92% category confidence means the model finds "dress" 92% likely *among the 24 category prompts*.

**Q26. What are the limitations of your evaluation?**
Small gallery size; category-level labels only (a "similar" item can match style but miss on category); zero-shot confidences are not calibrated; leave-one-out on product photos with clean backgrounds is easier than in-the-wild images.

## G. Advanced / discussion

**Q27. What are the failure modes of the system?**
Cluttered scenes with multiple garments (CLIP embeds the whole image), unusual poses/occlusion, fine-grained fabric confusion (satin vs silk), culturally specific garments underrepresented in CLIP's training data, and BLIP occasionally hallucinating attributes — mitigated by fusing it with CLIP's structured output.

**Q28. How would you improve the project?**
Fine-tune CLIP on fashion data (e.g., FashionCLIP), add garment detection/segmentation (grounding on the clothing region), learn outfit compatibility with a graph or Siamese network on Polyvore data, use FAISS for scale, and calibrate confidences with temperature scaling.

**Q29. Difference between CNN features (ResNet) and CLIP features for retrieval?**
ResNet features are optimized for ImageNet's 1000 object classes — strong on object identity, weaker on style/attribute semantics. CLIP features are supervised by natural language, so they encode concepts humans describe (color, style, occasion), which typically yields more "semantically satisfying" fashion retrieval.

**Q30. What is contrastive learning, in one line, and where does it appear here?**
Learning representations by pulling positive pairs together and pushing negatives apart in embedding space — it is exactly how CLIP's image–text space was trained, and it is why cosine similarity in that space is meaningful.
