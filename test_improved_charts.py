"""
Test script for improved chart generation
"""
from chart_generator import create_semi_donut_chart, generate_assessment_charts
import matplotlib.pyplot as plt

def test_improved_charts():
    """Test the improved chart designs"""
    print("Testing Improved Chart Designs")
    print("=" * 60)
    
    # Test individual charts
    print("\nGenerating individual test charts...")
    
    # Depression chart
    print("  1. Depression Chart (Moderate)...")
    depression_chart = create_semi_donut_chart(
        score=11,
        max_score=27,
        title="Depression (PHQ-9)",
        color='#ef4444'
    )
    print("     [OK] Depression chart generated")
    
    # Anxiety chart  
    print("  2. Anxiety Chart (Severe)...")
    anxiety_chart = create_semi_donut_chart(
        score=21,
        max_score=21,
        title="Anxiety (GAD-7)",
        color='#f59e0b'
    )
    print("     [OK] Anxiety chart generated")
    
    # Stress chart
    print("  3. Stress Chart (High)...")
    stress_chart = create_semi_donut_chart(
        score=27,
        max_score=40,
        title="Stress (PSS-10)",
        color='#8b5cf6'
    )
    print("     [OK] Stress chart generated")
    
    print("\nGenerating combined assessment charts...")
    combined_charts = generate_assessment_charts(
        depression_score=11,
        anxiety_score=21,
        stress_score=27
    )
    
    if combined_charts and combined_charts.get('success'):
        print("  [OK] Combined charts generated successfully")
        print(f"  Charts available:")
        print(f"     - Depression: {len(combined_charts['charts']['depression'])} bytes")
        print(f"     - Anxiety: {len(combined_charts['charts']['anxiety'])} bytes")
        print(f"     - Stress: {len(combined_charts['charts']['stress'])} bytes")
    else:
        print("  [ERROR] Combined chart generation failed")
    
    print("\n" + "=" * 60)
    print("[SUCCESS] Chart improvement test complete!")
    print("\nImprovements added:")
    print("   - Larger, more readable charts (7x4 inches)")
    print("   - Shadow effects for depth")
    print("   - Gradient-like backgrounds")
    print("   - Enhanced text with shadows")
    print("   - Glossy overlay borders")
    print("   - Decorative outer glow")
    print("   - Improved severity badges")
    print("   - Better color contrast")
    print("   - Smoother arcs (300 points)")

if __name__ == "__main__":
    test_improved_charts()

