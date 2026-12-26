/* All numbers come from the released README / docs (10M sentences x 30 epochs unless stated). */
window.DATA = {
  // columns: POS NER CoLA SST-2 MRPC STS-B QQP MNLI-m MNLI-mm QNLI RTE GLUE SQuAD-F1
  cols: ["POS","NER","CoLA","SST-2","MRPC","STS-B","QQP","MNLI","QNLI","RTE","GLUE","SQuAD F1"],
  main: [
    {n:"Random initialization", t:"ref", v:[72.1,26.1,2.6,65.5,73.9,60.7,62.9,53.2,70.7,53.8,55.8,6.7], mm:54.8},
    {n:"BERT",                   t:"base", v:[94.6,68.0,36.3,81.7,76.8,52.5,67.2,57.7,70.6,57.0,62.8,12.3], mm:59.2},
    {n:"SpanBERT",               t:"base", v:[92.7,64.0,31.9,80.6,76.1,72.5,70.0,58.6,74.0,51.3,64.7,1.0], mm:60.9},
    {n:"ELECTRA",                t:"weak", v:[77.4,50.9,53.2,63.6,75.4,23.1,57.0,48.1,63.2,54.5,55.3,7.5], mm:50.1},
    {n:"Data2vec",               t:"base", v:[93.9,64.7,28.8,80.7,76.2,58.9,68.2,60.1,74.5,54.9,63.0,13.1], mm:61.2},
    {n:"BootBERT",               t:"weak", v:[89.9,45.8,5.5,66.4,78.1,59.6,59.2,53.2,67.7,53.1,55.8,6.0], mm:54.0},
    {n:"VICReg †",               t:"weak", v:[46.5,7.7,7.6,69.2,71.5,24.1,61.7,45.3,58.9,48.4,48.6,4.2], mm:46.0},
    {n:"Barlow Twins †",         t:"weak", v:[27.4,0.4,1.9,60.8,62.8,21.2,54.3,40.8,53.7,46.6,43.2,1.9], mm:41.2},
    {n:"Naive T-JEPA (I-JEPA style) §", t:"weak", v:[16.0,0.0,3.3,47.1,0.0,4.1,24.8,34.7,52.0,50.9,31.5,1.9], mm:34.6},
    {n:"T-JEPA MSE top-k (ours)", t:"ours", v:[94.9,67.8,43.8,83.4,78.1,66.5,69.8,61.8,74.1,57.0,67.1,16.4], mm:63.3},
    {n:"Energy T-JEPA, K=16, β=1.2 (ours)", t:"ours", v:[95.1,67.7,41.1,83.3,77.4,65.9,69.6,61.1,74.3,55.6,66.3,17.6], mm:63.1},
    {n:"Energy T-JEPA, K=16, β=1.5 (ours)", t:"ours", v:[95.8,68.8,42.0,82.5,77.3,66.2,69.8,62.1,73.5,60.6,67.0,17.6], mm:63.5}
  ],

  // Energy T-JEPA vs BERT, frozen encoders (a = BERT, b = Energy T-JEPA); low = lower is better
  vsBert: [
    {l:"GLUE average", s:"linear probe", a:62.8, b:67.0, max:100},
    {l:"GLUE average", s:"two-layer MLP probe", a:68.4, b:71.4, max:100},
    {l:"SQuAD F1", s:"linear probe", a:12.3, b:17.6, max:30},
    {l:"STS-B, zero-shot", s:"last layer, Spearman", a:30.4, b:59.6, max:100},
    {l:"Sentence embeddings", s:"mean of 6 STS sets, training-free", a:26.1, b:50.7, max:100},
    {l:"Duplicate questions", s:"AP, training-free", a:8.6, b:34.1, max:100},
    {l:"Parts of speech, no labels", s:"k-means NMI ×100", a:28, b:53, max:100},
    {l:"Last-layer anisotropy", s:"lower is better", a:0.93, b:0.22, max:1, fmt:2, low:true},
    {l:"Hubness of tokens", s:"top-1% neighbour share, lower is better", a:20.9, b:3.2, max:25, fmt:1, low:true, pct:true}
  ],
  vsMse: [
    {l:"Plausible completions covered", s:"recall, ambiguous probes", a:0.18, b:0.66, max:1, fmt:2},
    {l:"POS accuracy", s:"frozen linear probe", a:94.9, b:95.8, max:100},
    {l:"SQuAD F1", s:"25% masking", a:16.4, b:17.6, max:30},
    {l:"SQuAD F1", s:"40% masking", a:8.0, b:15.9, max:30}
  ],

  amb: { // ImageNet-1K linear top-1: squared error vs energy score as target blocks grow
    groups:[{l:"Blocks 15–20%",s:"I-JEPA default",a:45.4,b:44.8},{l:"Blocks 25–30%",s:"",a:46.4,b:49.7},{l:"Blocks 35–40%",s:"",a:33.5,b:43.2}]
  },

  ft: [ // [model, frozen avg of 5 tasks, fine-tuned avg]
    {n:"BERT", c:"--bert", f:60.9, t:71.8},
    {n:"Data2vec", c:"--d2v", f:59.9, t:69.1},
    {n:"T-JEPA MSE top-k", c:"--mse", f:65.8, t:72.1},
    {n:"Energy T-JEPA", c:"--energy", f:65.7, t:71.8}
  ],

  sts: [ // zero-shot STS-B at layer 11 -> 12
    {n:"Untrained", c:"--muted", f:54.2, t:54.3},
    {n:"BERT", c:"--bert", f:62.8, t:30.4},
    {n:"Data2vec", c:"--d2v", f:56.4, t:50.4},
    {n:"T-JEPA MSE top-k", c:"--mse", f:56.8, t:57.1},
    {n:"Energy T-JEPA", c:"--energy", f:58.5, t:59.6}
  ],
  ani: [
    {n:"Untrained", c:"--muted", v:0.619},
    {n:"BERT", c:"--bert", v:0.934},
    {n:"Data2vec", c:"--d2v", v:0.028},
    {n:"T-JEPA MSE top-k", c:"--mse", v:0.431},
    {n:"Energy T-JEPA", c:"--energy", v:0.220}
  ],

  zs: {
    head:["Model","STS raw","STS cent.","Dup. raw","Dup. cent.","Clust. raw","Clust. cent.","QNLI n=100","QNLI n=1000"],
    rows:[["BERT",26.1,48.3,8.6,16.1,20.8,22.8,55.7,62.3],["Data2vec",41.9,43.4,28.9,35.2,14.9,14.4,59.9,64.8],
          ["T-JEPA MSE top-k",48.3,52.0,32.8,44.6,19.8,20.5,58.6,64.7],["Energy T-JEPA",50.7,53.1,34.1,47.6,23.4,23.6,58.4,64.8]]
  },

  plat: { // mutual 10-NN, WIT-1024 with DINOv2 / CLIP
    models:[{n:"Untrained",c:"--muted",d:0.028,c2:0.030},{n:"BERT (tokens)",c:"--bert",d:0.065,c2:0.089},{n:"Data2vec",c:"--d2v",d:0.051,c2:0.063},
            {n:"T-JEPA MSE top-k",c:"--mse",d:0.062,c2:0.080},{n:"Energy T-JEPA",c:"--energy",d:0.074,c2:0.092}]
  },
  hub: [{n:"BERT",c:"--bert",v:20.9},{n:"Data2vec",c:"--d2v",v:2.8},{n:"T-JEPA MSE top-k",c:"--mse",v:4.6},{n:"Energy T-JEPA",c:"--energy",v:3.2}],

  abl: {
    head:["Target","Objective","GLUE","SQuAD F1","Centroid gap","Spread"],
    rows:[["last layer, visible only","MSE (Naive T-JEPA) §",31.5,1.9,"–","–"],
          ["last layer","MSE",48.2,10.5,"−0.016","0.23"],
          ["last layer","energy, K=4, β=1 §",47.2,3.9,"−0.022","0.17"],
          ["top-8","MSE",67.1,16.4,"+0.022","0.66"],
          ["top-8","energy, K=4, β=1",65.1,12.7,"−0.014","0.64"],
          ["top-8","energy, K=16, β=1.5",67.0,17.6,"−0.005","0.65"]]
  },
  glue: { epochs:[10,20,30], series:[{n:"BERT",c:"--bert",v:[65.2,65.4,62.8]},{n:"T-JEPA MSE top-k",c:"--mse",v:[65.2,66.6,67.1]}] },

  qual: [
    {tab:"a cup of …", ctx:"she drank a cup of [MASK], which is hot and smells good.",
     oracle:["coffee","tea","water","milk","wine"],
     mse:[["coffee",0.95],["beer",0.95],["wine",0.95]], mseNote:"centroid cosine 0.96",
     en:[["beer",24],["wine",18],["coffee",15],["cocoa",11],["tea",9]]},
    {tab:"to the airport", ctx:"we took a [MASK] to the airport this morning.",
     oracle:["flight","plane","taxi","cab","bus"],
     mse:[["ride",0.92],["taxi",0.91],["flight",0.89]], mseNote:"centroid cosine 0.94",
     en:[["flight",18],["taxi",12],["car",10],["ride",10],["cab",6]]},
    {tab:"let the cat in", ctx:"she opened the [MASK] and let the cat in.",
     oracle:["door","window","gate","fridge","refrigerator"],
     mse:[["gate",0.92],["window",0.92],["curtains",0.91]], mseNote:"centroid cosine 0.92",
     en:[["window",33],["door",15],["gate",13],["blinds",6],["doorway",4]]},
    {tab:"closed by snow", ctx:"the [MASK] was closed because of the snow.",
     oracle:["road","bridge","school","track","gate"],
     mse:[["stadium",0.93],["bridge",0.92],["field",0.92]], mseNote:"centroid cosine 0.97",
     en:[["stadium",32],["station",15],["field",11],["bridge",9],["track",6]]},
    {tab:"in a jazz band", ctx:"he plays the [MASK] in a small jazz band.",
     oracle:["saxophone","trumpet","guitar","trombone","clarinet"],
     mse:[["organ",0.90],["horn",0.90],["instrument",0.90]], mseNote:"centroid cosine 0.88",
     en:[["blues",21],["instrument",20],["horn",16],["instruments",13],["organ",12]]}
  ],

  cones: [ // layer 12 of the 10M encoders: median angle to the mean direction (deg), anisotropy, zero-shot STS-B
    {n:"BERT", sub:"masked tokens", c:"--bert", med:11, ani:0.934, sts:30.4, cone:true, note:"mean state = 91% of the squared norm"},
    {n:"Data2vec", sub:"latent, linear head", c:"--d2v", med:80, ani:0.028, sts:50.4},
    {n:"T-JEPA MSE top-k", sub:"latent, squared error", c:"--mse", med:44, ani:0.431, sts:57.1},
    {n:"Energy T-JEPA", sub:"latent, energy score", c:"--energy", med:61, ani:0.220, sts:59.6}
  ],

  img: { // I-JEPA ViT-S/16, ImageNet-1K, 100 epochs; top-1 (%) of the frozen encoder
    settings: [
      {id:"15–20%", label:"15–20% blocks", sub:"I-JEPA default", f:.18, dLin:-0.6, dKnn:-1.1,
       se:{lin:45.4,low:21.5,knn:34.5}, en:{lin:44.8,low:20.3,knn:33.4}, l1:{lin:43.3,low:19.0,knn:31.9}},
      {id:"25–30%", label:"25–30% blocks", sub:"", f:.28, dLin:3.3, dKnn:5.5,
       se:{lin:46.4,low:20.4,knn:33.7}, en:{lin:49.7,low:23.8,knn:39.1}},
      {id:"35–40%", label:"35–40% blocks", sub:"", f:.38, dLin:9.8, dKnn:10.0,
       se:{lin:33.5,low:11.8,knn:17.3}, en:{lin:43.2,low:17.9,knn:27.3}}
    ]
  },

  matrix: [ // rows = target, cols = objective (10M, x100)
    {t:"last", o:"mse", name:"Last-layer target · squared error", glue:48.2, sq:10.5, gap:"−0.016", spread:0.23, state:"weak",
     say:"The encoder merges the completions (spread 0.23 against 0.66 with averaged targets), so the predictor has little to separate. Trains, but stays weak."},
    {t:"last", o:"en", name:"Last-layer target · energy score (K=4, β=1)", glue:47.2, sq:3.9, gap:"−0.022", spread:0.17, state:"collapsed",
     say:"Collapsed (§). A distributional loss cannot rescue a target that has already merged the completions: the target guards the encoder."},
    {t:"top", o:"mse", name:"Top-8 averaged target · squared error", glue:67.1, sq:16.4, gap:"+0.022", spread:0.66, state:"centroid",
     say:"The encoder keeps completions apart (spread 0.66) and the model beats BERT, but the predictor's output drifts to the centroid: gap +0.022 and one completion covered."},
    {t:"top", o:"en", name:"Top-8 averaged target · energy score (K=16, β=1.5)", glue:67.0, sq:17.6, gap:"−0.005", spread:0.65, state:"good",
     say:"Same encoder-level spread, and the predictor stays below the centroid (gap −0.005), covering four of eight completions. Best SQuAD F1 of the table."}
  ],
  naive: {name:"Naive T-JEPA (I-JEPA transferred unchanged)", glue:31.5, sq:1.9, say:"Collapsed in the first 1.1k steps and ends below the untrained encoder (GLUE 55.8)."},

  radar: { // frozen linear probe, 10M
    axes:["POS","NER","CoLA","SST-2","MRPC","STS-B","QQP","MNLI","QNLI","RTE"],
    models:[
      {n:"BERT", c:"--bert", v:[94.6,68.0,36.3,81.7,76.8,52.5,67.2,57.7,70.6,57.0]},
      {n:"Data2vec", c:"--d2v", v:[93.9,64.7,28.8,80.7,76.2,58.9,68.2,60.1,74.5,54.9]},
      {n:"T-JEPA MSE top-k", c:"--mse", v:[94.9,67.8,43.8,83.4,78.1,66.5,69.8,61.8,74.1,57.0]},
      {n:"Energy T-JEPA", c:"--energy", v:[95.8,68.8,42.0,82.5,77.3,66.2,69.8,62.1,73.5,60.6]}
    ]
  },

  scale: { // frozen probes, head seed 0; 1M→10M grows data+compute, 10M→100M grows data only (same 293k steps)
    trend:{
      head:["Model","GLUE 1M","GLUE 10M","GLUE 100M","POS 1M","POS 10M","POS 100M","SQuAD F1 1M","SQuAD F1 10M","SQuAD F1 100M"],
      rows:[
        ["BERT",63.6,62.8,"65.1†",93.9,94.6,94.2,11.9,12.3,12.5],
        ["T-JEPA MSE top-k",63.7,67.1,63.5,94.6,94.9,94.9,12.5,16.4,3.8],
        ["Energy T-JEPA (K=16, β=1.5)",63.6,67.0,66.7,94.8,95.8,95.0,12.3,17.6,19.0],
        ["Δ Energy T-JEPA − BERT","0.0","+4.2","+1.7","+1.0","+1.3","+0.8","+0.4","+5.4","+6.5"]
      ]
    },
    epochs:{
      head:["Model","Epoch","POS","NER","STS-B","QQP","GLUE avg","GLUE avg, 10M at same step","SQuAD F1","SQuAD EM"],
      rows:[
        ["Random initialization","0",72.0,26.1,60.7,62.9,55.8,"55.8",6.7,0.8],
        ["BERT","1",94.2,64.9,67.7,68.3,65.1,"65.2",12.5,6.4],
        ["BERT","2†","94.8","67.1","62.1","68.4","64.5","65.4","12.9","6.7"],
        ["BERT","3†","95.0","67.7","56.6","65.8","63.0","62.8","11.9","5.9"],
        ["T-JEPA MSE top-k","1",95.5,71.4,66.1,69.6,65.3,"65.2",14.7,8.8],
        ["T-JEPA MSE top-k","2",95.1,68.1,59.6,67.2,63.8,"66.6",7.3,4.7],
        ["T-JEPA MSE top-k","3",94.9,65.0,59.1,68.2,63.5,"67.1",3.8,2.5],
        ["Energy T-JEPA","1",95.2,72.1,65.4,68.4,65.4,"65.0",14.6,8.8],
        ["Energy T-JEPA","2",95.4,68.8,66.4,70.0,66.4,"66.3",17.9,11.4],
        ["Energy T-JEPA","3",95.0,66.8,66.8,70.0,66.7,"67.0",19.0,12.2]
      ]
    }
  },

  score: { // [claim, vs BERT, vs MSE top-k, detail]
    head:["Claim","vs BERT","vs T-JEPA MSE top-k","Detail"],
    rows:[
      ["GLUE average, frozen linear probe","win","tie","67.0 vs 62.8 vs 67.1"],
      ["SQuAD F1, frozen","win","win","17.6 vs 12.3 vs 16.4 (paired +1.3 over MSE)"],
      ["POS accuracy, frozen","win","win","95.8 vs 94.6 vs 94.9 (+0.9 over MSE)"],
      ["GLUE-5 and SQuAD, fully fine-tuned","tie","tie","71.8 vs 71.8 vs 72.1; SQuAD F1 80.3 vs 80.4 vs 80.8"],
      ["Zero-shot STS-B, last layer","win","win","59.6 vs 30.4 vs 57.1"],
      ["Training-free sentence embeddings","win","win","STS 50.7 vs 26.1 vs 48.3; clustering +3.6 over MSE"],
      ["Last-layer anisotropy","win","tie","0.22 vs 0.93 vs 0.43; MSE shows no cone either"],
      ["Hubness of tokens","win","win","3.2% vs 20.9% vs 4.6%; Data2vec lowest (2.8%)"],
      ["Alignment with DINOv2 / CLIP","tie","win","Energy > MSE > Data2vec in 32/32; BERT on par"],
      ["Calibration (ECE, ambiguous probes)","tie","tie","0.023 vs 0.019 vs 0.041, differences not significant"],
      ["Predictor spread equals error, covers completions","n/a","win","spread/skill 1.01; recall 0.64 vs 0.20"],
      ["ImageNet linear top-1, default masking","n/a","loss","−0.6 vs squared error"],
      ["ImageNet linear top-1, large blocks","n/a","win","+9.8 vs squared error (35–40% blocks)"],
      ["GLUE average, 100M fresh sentences, same compute","win","win","66.7 vs 65.1 vs 63.5"],
      ["SQuAD F1, 100M fresh sentences, same compute","win","win","19.0 vs 12.5 vs 3.8 (paired +6.5 / +15.2)"],
      ["Pretraining compute (GPU-hours)","loss","loss","37.6 vs BERT 9.5 vs MSE 13.3 (2.8× MSE)"]
    ]
  },

  lean: [
    ["prop:mse","Squared error = ‖y − μ‖² + V","sq_error_decomp"],
    ["setup","Pairwise form of V","spread_pairwise"],
    ["cor:two-level (a)","Unique minimizer μ, strictly inside the sphere, equal to no completion","sq_error_min_iff, centroid_inside, centroid_ne_completion"],
    ["cor:two-level (b)","V = 0 only if all completions coincide","spread_eq_zero_iff"],
    ["prop:residual","Residual over contexts; zero iff the target is a function of the context","residual_decomp, residual_eq_zero_iff"],
    ["cor:diameter","Concentrated law ⇒ near-valid centroid","mean_sub_le, norm_mean_ge"],
    ["prop:collision","Pair-mass floor ½ Δ^β (1 − 2^(−H₂)), every β > 0","collision_floor, collision_entropy_identity"],
    ["prop:es","Energy score = ½ energy distance + const; P is the unique minimizer","score_decomp, score_min, score_eq_min_iff"],
    ["cor:es-centroid","Every point predictor, the centroid included, is strictly worse","point_strictly_suboptimal"],
    ["rem:beta2","At β = 2 the score is ‖m_F − μ_P‖² + V_P (sees only the mean)","score_two"]
  ]
};
