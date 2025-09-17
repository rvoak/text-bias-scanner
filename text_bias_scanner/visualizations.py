"""Visualization utilities for bias analysis results."""

from typing import List, Dict, Any
import json
from .types import BiasResult, BiasCategory


class BiasVisualizer:
    """Creates visualizations for bias analysis results."""
    
    def __init__(self):
        self.results = []
    
    def add_result(self, result: BiasResult):
        """Add a bias result to the visualization data."""
        self.results.append(result)
    
    def generate_dashboard_data(self) -> Dict[str, Any]:
        """Generate data structure for interactive dashboard."""
        if not self.results:
            return {"error": "No bias results to visualize"}
        
        # Aggregate results by category
        category_scores = {}
        category_terms = {}
        
        for result in self.results:
            cat_name = result.category.value
            if cat_name not in category_scores:
                category_scores[cat_name] = []
                category_terms[cat_name] = []
            
            category_scores[cat_name].append(result.score)
            category_terms[cat_name].extend(result.flagged_terms)
        
        # Calculate averages and prepare chart data
        chart_data = []
        for category, scores in category_scores.items():
            avg_score = sum(scores) / len(scores) if scores else 0
            chart_data.append({
                "category": category,
                "score": round(avg_score, 3),
                "count": len(scores),
                "terms": list(set(category_terms[category]))
            })
        
        return {
            "summary": {
                "total_results": len(self.results),
                "categories_detected": len(category_scores),
                "overall_bias_score": round(
                    sum(r.score for r in self.results) / len(self.results), 3
                )
            },
            "categories": chart_data,
            "timeline": self._generate_timeline_data(),
            "heatmap": self._generate_heatmap_data()
        }
    
    def _generate_timeline_data(self) -> List[Dict[str, Any]]:
        """Generate timeline data for bias trends."""
        # Simplified timeline - in real implementation, would use timestamps
        timeline = []
        for i, result in enumerate(self.results):
            timeline.append({
                "index": i,
                "category": result.category.value,
                "score": result.score,
                "confidence": result.confidence
            })
        return timeline
    
    def _generate_heatmap_data(self) -> Dict[str, Any]:
        """Generate heatmap data for bias intensity mapping."""
        heatmap = {
            "rows": [cat.value for cat in BiasCategory],
            "columns": ["Low", "Medium", "High"],
            "data": []
        }
        
        for category in BiasCategory:
            cat_results = [r for r in self.results if r.category == category]
            if not cat_results:
                heatmap["data"].append([0, 0, 0])
                continue
            
            low = sum(1 for r in cat_results if r.score <= 0.3)
            medium = sum(1 for r in cat_results if 0.3 < r.score <= 0.7)
            high = sum(1 for r in cat_results if r.score > 0.7)
            
            heatmap["data"].append([low, medium, high])
        
        return heatmap
    
    def export_json(self, filepath: str):
        """Export visualization data to JSON file."""
        dashboard_data = self.generate_dashboard_data()
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(dashboard_data, f, indent=2, ensure_ascii=False)
    
    def generate_html_report(self) -> str:
        """Generate a simple HTML report with bias analysis results."""
        dashboard_data = self.generate_dashboard_data()
        
        html = """
<!DOCTYPE html>
<html>
<head>
    <title>Text Bias Analysis Report</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; }
        .summary { background: #f5f5f5; padding: 15px; border-radius: 5px; }
        .category { margin: 15px 0; padding: 10px; border-left: 4px solid #007acc; }
        .score { font-weight: bold; color: #d63384; }
        .terms { color: #6c757d; font-size: 0.9em; }
    </style>
</head>
<body>
    <h1>Text Bias Analysis Report</h1>
    
    <div class="summary">
        <h2>Summary</h2>
        <p>Total Results: {total_results}</p>
        <p>Categories Detected: {categories_detected}</p>
        <p>Overall Bias Score: <span class="score">{overall_score}</span></p>
    </div>
    
    <h2>Category Breakdown</h2>
""".format(
            total_results=dashboard_data["summary"]["total_results"],
            categories_detected=dashboard_data["summary"]["categories_detected"],
            overall_score=dashboard_data["summary"]["overall_bias_score"]
        )
        
        for category in dashboard_data["categories"]:
            html += """
    <div class="category">
        <h3>{category}</h3>
        <p>Score: <span class="score">{score}</span> (from {count} samples)</p>
        <p class="terms">Flagged terms: {terms}</p>
    </div>
""".format(
                category=category["category"],
                score=category["score"],
                count=category["count"],
                terms=", ".join(category["terms"][:10])  # Limit to first 10 terms
            )
        
        html += """
</body>
</html>
"""
        
        return html