import json
import time
from pathlib import Path
from typing import Dict
from collections import defaultdict
from transformers import BlipProcessor, BlipForConditionalGeneration, Blip2Processor, Blip2ForConditionalGeneration
import torch
from PIL import Image
from rouge_score import rouge_scorer
from bert_score import score as bert_score

class VLMEvaluator:
    def __init__(self, dataset_path: str, results_path: str = "results"):
        self.dataset_path = Path(dataset_path)
        self.results_path = Path(results_path)
        self.results_path.mkdir(exist_ok=True)
        
        # Detectar dispositivo (MPS para M4)
        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
            print("Usando GPU Apple Silicon (MPS)")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
            print("Usando GPU CUDA")
        else:
            self.device = torch.device("cpu")
            print("Usando CPU")
        
        with open(self.dataset_path / "metadata.json", "r") as f:
            self.dataset = json.load(f)
        
        self.rouge_scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
        
        print(f"\nDataset: {len(self.dataset)} imagenes")
        print(f"Categorias: {set(item['category'] for item in self.dataset)}\n")
    
    def evaluate_blip(self):
        print("="*60)
        print("Evaluando BLIP (Base)")
        print("="*60)
        
        print("Cargando modelo...")
        processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        model = BlipForConditionalGeneration.from_pretrained(
            "Salesforce/blip-image-captioning-base",
            torch_dtype=torch.float16
        ).to(self.device)
        print(f"Modelo cargado en {self.device}\n")
        
        results = []
        times = []
        
        for idx, item in enumerate(self.dataset, 1):
            img_path = str(self.dataset_path / item["image"])
            print(f"[{idx}/{len(self.dataset)}] {item['image']}")
            
            try:
                image = Image.open(img_path).convert("RGB")
                inputs = processor(image, return_tensors="pt").to(self.device)
                
                start = time.time()
                with torch.no_grad():
                    outputs = model.generate(**inputs, max_new_tokens=50)
                inference_time = time.time() - start
                times.append(inference_time)
                
                prediction = processor.decode(outputs[0], skip_special_tokens=True).strip()
                
                results.append({
                    "image": item["image"],
                    "category": item["category"],
                    "reference": item["caption"],
                    "prediction": prediction,
                    "inference_time": inference_time
                })
                
                print(f"  Tiempo: {inference_time:.2f}s")
                
            except Exception as e:
                print(f"  ERROR: {str(e)}")
                continue
        
        metrics = self._calculate_metrics(results, "blip-base")
        
        with open(self.results_path / "blip_results.json", "w") as f:
            json.dump({"metrics": metrics, "results": results}, f, indent=2)
        
        self._print_metrics(metrics)
        return metrics
    
    def evaluate_blip2(self):
        print("="*60)
        print("Evaluando BLIP-2")
        print("="*60)
        
        print("Cargando modelo...")
        processor = Blip2Processor.from_pretrained("Salesforce/blip2-opt-2.7b")
        model = Blip2ForConditionalGeneration.from_pretrained(
            "Salesforce/blip2-opt-2.7b",
            torch_dtype=torch.float16
        ).to(self.device)
        print(f"Modelo cargado en {self.device}\n")
        
        results = []
        times = []
        
        for idx, item in enumerate(self.dataset, 1):
            img_path = str(self.dataset_path / item["image"])
            print(f"[{idx}/{len(self.dataset)}] {item['image']}")
            
            try:
                image = Image.open(img_path).convert("RGB")
                inputs = processor(image, return_tensors="pt").to(self.device)
                
                start = time.time()
                with torch.no_grad():
                    outputs = model.generate(**inputs, max_new_tokens=50)
                inference_time = time.time() - start
                times.append(inference_time)
                
                prediction = processor.decode(outputs[0], skip_special_tokens=True).strip()
                
                results.append({
                    "image": item["image"],
                    "category": item["category"],
                    "reference": item["caption"],
                    "prediction": prediction,
                    "inference_time": inference_time
                })
                
                print(f"  Tiempo: {inference_time:.2f}s")
                
            except Exception as e:
                print(f"  ERROR: {str(e)}")
                continue
        
        metrics = self._calculate_metrics(results, "blip2-opt-2.7b")
        
        with open(self.results_path / "blip2_results.json", "w") as f:
            json.dump({"metrics": metrics, "results": results}, f, indent=2)
        
        self._print_metrics(metrics)
        return metrics
    
    def _calculate_metrics(self, results: list, model_name: str) -> Dict:
        predictions = [r["prediction"] for r in results]
        references = [r["reference"] for r in results]
        
        # ROUGE-L
        rouge_scores = []
        for pred, ref in zip(predictions, references):
            score = self.rouge_scorer.score(ref, pred)
            rouge_scores.append(score['rougeL'].fmeasure)
        rouge_avg = sum(rouge_scores) / len(rouge_scores)
        
        # BERTScore
        P, R, F1 = bert_score(predictions, references, lang='en', verbose=False, device=str(self.device))
        bertscore_avg = F1.mean().item()
        
        # Por categoria
        category_results = defaultdict(lambda: {"predictions": [], "references": []})
        for r in results:
            category_results[r["category"]]["predictions"].append(r["prediction"])
            category_results[r["category"]]["references"].append(r["reference"])
        
        category_metrics = {}
        for category, data in category_results.items():
            cat_rouge = []
            for pred, ref in zip(data["predictions"], data["references"]):
                score = self.rouge_scorer.score(ref, pred)
                cat_rouge.append(score['rougeL'].fmeasure)
            
            P_cat, R_cat, F1_cat = bert_score(
                data["predictions"], 
                data["references"], 
                lang='en', 
                verbose=False,
                device=str(self.device)
            )
            
            category_metrics[category] = {
                "rouge_l": sum(cat_rouge) / len(cat_rouge),
                "bert_score": F1_cat.mean().item(),
                "samples": len(data["predictions"])
            }
        
        times = [r["inference_time"] for r in results]
        
        return {
            "model": model_name,
            "total_samples": len(results),
            "rouge_l": rouge_avg,
            "bert_score": bertscore_avg,
            "avg_time": sum(times) / len(times) if times else 0,
            "total_time": sum(times) if times else 0,
            "by_category": category_metrics
        }
    
    def _print_metrics(self, metrics: Dict):
        print(f"\n{'-'*60}")
        print(f"Modelo: {metrics['model']}")
        print(f"{'-'*60}")
        print(f"Muestras: {metrics['total_samples']}")
        print(f"ROUGE-L: {metrics['rouge_l']:.4f}")
        print(f"BERTScore: {metrics['bert_score']:.4f}")
        print(f"Tiempo promedio: {metrics['avg_time']:.2f}s")
        print(f"Tiempo total: {metrics['total_time']:.2f}s")
        
        print(f"\nPor categoria:")
        for cat, m in metrics['by_category'].items():
            print(f"  {cat} (n={m['samples']}): ROUGE-L={m['rouge_l']:.4f}, BERTScore={m['bert_score']:.4f}")
        print(f"{'-'*60}\n")
    
    def analyze_results(self, blip_metrics: Dict, blip2_metrics: Dict):
        print("\n" + "="*60)
        print("ANALISIS COMPARATIVO")
        print("="*60)
        
        analysis = []
        
        analysis.append("\n1. METRICAS GLOBALES\n")
        analysis.append(f"{'Metrica':<15} {'BLIP-Base':<15} {'BLIP-2':<15} {'Mejor':<15}")
        analysis.append("-" * 60)
        
        better_rouge = "BLIP-Base" if blip_metrics['rouge_l'] > blip2_metrics['rouge_l'] else "BLIP-2"
        analysis.append(f"{'ROUGE-L':<15} {blip_metrics['rouge_l']:<15.4f} {blip2_metrics['rouge_l']:<15.4f} {better_rouge:<15}")
        
        better_bert = "BLIP-Base" if blip_metrics['bert_score'] > blip2_metrics['bert_score'] else "BLIP-2"
        analysis.append(f"{'BERTScore':<15} {blip_metrics['bert_score']:<15.4f} {blip2_metrics['bert_score']:<15.4f} {better_bert:<15}")
        
        faster = "BLIP-Base" if blip_metrics['avg_time'] < blip2_metrics['avg_time'] else "BLIP-2"
        analysis.append(f"{'Velocidad (s)':<15} {blip_metrics['avg_time']:<15.2f} {blip2_metrics['avg_time']:<15.2f} {faster:<15}")
        
        analysis.append("\n2. ANALISIS POR CATEGORIA\n")
        
        categories = set(blip_metrics['by_category'].keys())
        for cat in sorted(categories):
            b_cat = blip_metrics['by_category'].get(cat, {})
            b2_cat = blip2_metrics['by_category'].get(cat, {})
            
            analysis.append(f"\n{cat}:")
            analysis.append(f"  BLIP-Base - ROUGE-L: {b_cat.get('rouge_l', 0):.4f}, BERTScore: {b_cat.get('bert_score', 0):.4f}")
            analysis.append(f"  BLIP-2    - ROUGE-L: {b2_cat.get('rouge_l', 0):.4f}, BERTScore: {b2_cat.get('bert_score', 0):.4f}")
            
            if b_cat.get('rouge_l', 0) > b2_cat.get('rouge_l', 0):
                analysis.append(f"  Mejor: BLIP-Base (+{b_cat.get('rouge_l', 0) - b2_cat.get('rouge_l', 0):.4f} ROUGE-L)")
            else:
                analysis.append(f"  Mejor: BLIP-2 (+{b2_cat.get('rouge_l', 0) - b_cat.get('rouge_l', 0):.4f} ROUGE-L)")
        
        analysis.append("\n3. CONCLUSIONES\n")
        
        if blip_metrics['rouge_l'] > blip2_metrics['rouge_l']:
            analysis.append("- BLIP-Base obtiene mejor similitud lexica (ROUGE-L)")
        else:
            analysis.append("- BLIP-2 obtiene mejor similitud lexica (ROUGE-L)")
        
        if blip_metrics['bert_score'] > blip2_metrics['bert_score']:
            analysis.append("- BLIP-Base obtiene mejor similitud semantica (BERTScore)")
        else:
            analysis.append("- BLIP-2 obtiene mejor similitud semantica (BERTScore)")
        
        if blip_metrics['avg_time'] < blip2_metrics['avg_time']:
            analysis.append("- BLIP-Base es mas rapido en inferencia")
        else:
            analysis.append("- BLIP-2 es mas rapido en inferencia")
        
        diff_time = abs(blip_metrics['avg_time'] - blip2_metrics['avg_time'])
        analysis.append(f"- Diferencia de velocidad: {diff_time:.2f}s por imagen")
        
        # Calculo de aceleracion con GPU
        if str(self.device) == "mps":
            analysis.append(f"- Aceleracion GPU (MPS): {blip_metrics['avg_time']:.2f}s y {blip2_metrics['avg_time']:.2f}s")
        
        analysis.append("\n4. VIABILIDAD TIEMPO REAL\n")
        
        for name, metrics in [("BLIP-Base", blip_metrics), ("BLIP-2", blip2_metrics)]:
            if metrics['avg_time'] < 0.5:
                analysis.append(f"- {name}: Viable para tiempo real (<0.5s)")
            elif metrics['avg_time'] < 1.0:
                analysis.append(f"- {name}: Viable para near-real-time (<1s)")
            elif metrics['avg_time'] < 3.0:
                analysis.append(f"- {name}: Aceptable para aplicaciones interactivas (<3s)")
            else:
                analysis.append(f"- {name}: Requiere optimizacion para uso interactivo (>{metrics['avg_time']:.1f}s)")
        
        analysis.append("\n5. LIMITACIONES DETECTADAS\n")
        
        best_cat = max(blip_metrics['by_category'].items(), key=lambda x: x[1]['rouge_l'])
        worst_cat = min(blip_metrics['by_category'].items(), key=lambda x: x[1]['rouge_l'])
        
        analysis.append(f"- Mejor categoria: {best_cat[0]} (ROUGE-L: {best_cat[1]['rouge_l']:.4f})")
        analysis.append(f"- Peor categoria: {worst_cat[0]} (ROUGE-L: {worst_cat[1]['rouge_l']:.4f})")
        analysis.append(f"- Variacion por categoria: {(best_cat[1]['rouge_l'] - worst_cat[1]['rouge_l']):.4f}")
        
        analysis.append("\n6. EXPLICACION DE METRICAS\n")
        analysis.append("- ROUGE-L: Mide la subsecuencia comun mas larga entre prediccion y referencia")
        analysis.append("  Rango: 0-1 (mayor es mejor). Evalua similitud lexica y orden de palabras")
        analysis.append("- BERTScore: Usa embeddings de BERT para medir similitud semantica")
        analysis.append("  Rango: 0-1 (mayor es mejor). Captura significado mas alla de palabras exactas")
        
        analysis.append("\n7. HARDWARE Y OPTIMIZACION\n")
        analysis.append(f"- Dispositivo usado: {self.device}")
        analysis.append("- BLIP-Base: 224M parametros, mas rapido")
        analysis.append("- BLIP-2: 2.7B parametros, mejor calidad")
        if str(self.device) == "mps":
            analysis.append("- GPU Apple Silicon (MPS) acelera inferencia significativamente")
        
        analysis_text = "\n".join(analysis)
        print(analysis_text)
        
        with open(self.results_path / "analysis.txt", "w") as f:
            f.write(analysis_text)
        
        print(f"\nAnalisis guardado en: results/analysis.txt")

if __name__ == "__main__":
    print("Iniciando evaluacion VLMs\n")
    
    evaluator = VLMEvaluator("dataset")
    
    blip_metrics = evaluator.evaluate_blip()
    blip2_metrics = evaluator.evaluate_blip2()
    
    evaluator.analyze_results(blip_metrics, blip2_metrics)
    
    print("\n" + "="*60)
    print("EVALUACION COMPLETADA")
    print("="*60)
    print("\nResultados guardados en:")
    print("  - results/blip_results.json")
    print("  - results/blip2_results.json")
    print("  - results/analysis.txt")