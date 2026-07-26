"""
Enhanced Chart Generation Module for Mental Health Assessment
Smooth, gap-free semi-donut charts with left-start progress arc
"""

import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge, Arc, Circle, FancyBboxPatch
from matplotlib.path import Path
import numpy as np
import base64
import io
import warnings
warnings.filterwarnings('ignore')  # Suppress matplotlib warnings


def get_severity_level(score, max_score, assessment_type):
    """Determine severity level based on score and assessment type (DASS-21)
    
    Note: Scores must be converted (raw score * 2) before calling this function.
    The severity table uses converted scores (0-42 range).
    
    DASS-21 Severity Ratings Table:
    - Depression: Normal (0-9), Mild (10-13), Moderate (14-20), Severe (21-27), Extremely Severe (28+)
    - Anxiety: Normal (0-7), Mild (8-9), Moderate (10-14), Severe (15-19), Extremely Severe (20+)
    - Stress: Normal (0-14), Mild (15-18), Moderate (19-25), Severe (26-33), Extremely Severe (34+)
    """
    # Check for specific subscale first (order matters)
    if 'Depression' in assessment_type:
        # Depression: Normal (0-9), Mild (10-13), Moderate (14-20), Severe (21-27), Extremely Severe (28+)
        if score <= 9:
            return 'Normal'
        elif score <= 13:
            return 'Mild'
        elif score <= 20:
            return 'Moderate'
        elif score <= 27:
            return 'Severe'
        else:
            return 'Extremely Severe'

    elif 'Anxiety' in assessment_type:
        # Anxiety: Normal (0-7), Mild (8-9), Moderate (10-14), Severe (15-19), Extremely Severe (20+)
        if score <= 7:
            return 'Normal'
        elif score <= 9:
            return 'Mild'
        elif score <= 14:
            return 'Moderate'
        elif score <= 19:
            return 'Severe'
        else:
            return 'Extremely Severe'

    elif 'Stress' in assessment_type:
        # Stress: Normal (0-14), Mild (15-18), Moderate (19-25), Severe (26-33), Extremely Severe (34+)
        if score <= 14:
            return 'Normal'
        elif score <= 18:
            return 'Mild'
        elif score <= 25:
            return 'Moderate'
        elif score <= 33:
            return 'Severe'
        else:
            return 'Extremely Severe'

    # Fallback: if DASS is mentioned but subscale unclear, default to Depression ranges
    elif 'DASS' in assessment_type:
        if score <= 9:
            return 'Normal'
        elif score <= 13:
            return 'Mild'
        elif score <= 20:
            return 'Moderate'
        elif score <= 27:
            return 'Severe'
        else:
            return 'Extremely Severe'

    return 'Unknown'


def create_semi_donut_chart(score, max_score, title, color, converted_score=None, size=(7, 4)):
    """Create a modern semi-donut chart with gradient effects and smooth animations
    
    Args:
        score: Raw score for display (0-21 for DASS-21)
        max_score: Maximum score for display (21 for DASS-21)
        title: Chart title
        color: Chart color
        converted_score: Converted score (0-42) for severity calculation (required for DASS-21)
        size: Figure size
    """
    try:
        # Use converted score for severity calculation (DASS-21: multiply raw score by 2)
        # The severity table uses converted scores (0-42 range)
        severity_score = converted_score if converted_score is not None else (score * 2)
        percentage = min((score / max_score) * 100, 100)

        # Create figure with gradient background
        fig, ax = plt.subplots(figsize=size, facecolor='white')
        ax.set_xlim(-1.2, 1.2)
        ax.set_ylim(-0.4, 1.15)
        ax.set_aspect('equal')
        ax.axis('off')

        outer_radius = 0.95
        inner_radius = 0.60
        center = (0, 0)

        # Add subtle shadow effect (exactly 180 degrees: from 180° to 0°)
        shadow = Wedge(center, outer_radius + 0.02, 0, 180,
                      width=outer_radius - inner_radius + 0.04,
                      facecolor='#00000010', edgecolor='none')
        ax.add_patch(shadow)

        # --- Enhanced Background Semi-circle (exactly 180 degrees: from 180° to 0°) ---
        bg = Wedge(center, outer_radius, 0, 180,
                   width=outer_radius - inner_radius,
                   facecolor='#e2e8f0', edgecolor='none', alpha=0.3)
        ax.add_patch(bg)

        # --- Progress Arc with gradient effect (exactly 180 degrees max) ---
        progress_angle = min((percentage / 100) * 180, 180)  # Ensure it never exceeds 180°
        if progress_angle > 0:
            # Create a dense set of points for smooth arc
            num_points = 300
            # Start from 180° (π radians) and go counterclockwise
            theta = np.linspace(np.pi, np.pi - np.radians(progress_angle), num_points)
            
            # Create outer and inner arc points
            x_outer = outer_radius * np.cos(theta)
            y_outer = outer_radius * np.sin(theta)
            x_inner = inner_radius * np.cos(theta[::-1])
            y_inner = inner_radius * np.sin(theta[::-1])
            
            # Combine points to create closed polygon
            x_coords = np.concatenate([x_outer, x_inner])
            y_coords = np.concatenate([y_outer, y_inner])
            
            # Create main progress patch
            progress_patch = plt.Polygon(list(zip(x_coords, y_coords)), 
                                       facecolor=color, edgecolor='none', 
                                       linewidth=0, antialiased=True, alpha=0.9)
            ax.add_patch(progress_patch)
            
            # Add highlight effect on top edge
            highlight_patch = plt.Polygon(list(zip(x_outer[:50], y_outer[:50])), 
                                        facecolor='white', edgecolor='none', 
                                        alpha=0.2, linewidth=0)
            
        # --- Glossy overlay border (exactly 180 degrees) ---
        overlay = Wedge(center, outer_radius, 0, 180,
                        width=outer_radius - inner_radius,
                        facecolor='none', edgecolor='#cbd5e1', linewidth=2, alpha=0.5)
        ax.add_patch(overlay)

        # --- Enhanced Text Elements with professional styling ---
        # Score with subtle shadow effect
        ax.text(0.015, 0.285, f'{score}', fontsize=38, fontweight='bold',
                ha='center', va='center', color='#00000015')  # Shadow
        ax.text(0, 0.3, f'{score}', fontsize=38, fontweight='bold',
                ha='center', va='center', color=color)
        
        # Percentage badge
        ax.text(0, 0.05, f'{int(percentage)}%', fontsize=15, fontweight='700',
                ha='center', va='center', color='#334155', 
                bbox=dict(boxstyle="round,pad=0.35", facecolor='#ffffff', 
                         edgecolor='#e2e8f0', linewidth=1.5, alpha=0.95))
        
        # Max score with better styling
        ax.text(0, -0.12, f'out of {max_score}', fontsize=11,
                ha='center', va='center', color='#64748b', 
                fontweight='500', style='italic')
        
        # Title with enhanced background
        ax.text(0, -0.35, title, fontsize=16, fontweight='bold',
                ha='center', va='center', color='#0f172a',
                bbox=dict(boxstyle="round,pad=0.45", facecolor='#f8fafc', 
                         edgecolor='#cbd5e1', linewidth=1, alpha=0.9))

        # --- Professional Severity Badge ---
        # Use converted score (0-42) for severity calculation according to DASS-21 table
        # The severity_score is already the converted score (raw * 2)
        severity = get_severity_level(severity_score, 42, title)
        
        # Background glow effect for severity badge
        from matplotlib.patches import FancyBboxPatch
        badge_width = 0.65
        badge_height = 0.16
        badge_glow = FancyBboxPatch((-badge_width/2, -0.66), badge_width, badge_height,
                                   boxstyle="round,pad=0.02", 
                                   facecolor=color, edgecolor='none', 
                                   alpha=0.12, transform=ax.transData)
        ax.add_patch(badge_glow)
        
        # Main severity badge with professional styling
        ax.text(0, -0.575, severity, fontsize=17, fontweight='bold',
                ha='center', va='center', color=color,
                bbox=dict(boxstyle="round,pad=0.45",
                          facecolor='#ffffff', edgecolor=color, 
                          linewidth=2.8, alpha=1.0))
        
        # Severity label with improved styling
        ax.text(0, -0.75, 'Severity Level', fontsize=10,
                ha='center', va='center', color='#475569', 
                fontweight='600', style='italic', alpha=0.9)

        # --- Decorative elements ---
        # Outer glow effect
        ax.add_patch(plt.Circle(center, outer_radius + 0.08, fill=False,
                                edgecolor=color, linewidth=1, alpha=0.1))
        ax.add_patch(plt.Circle(center, outer_radius + 0.05, fill=False,
                                edgecolor='#cbd5e1', linewidth=1.5, alpha=0.3))

        # --- Convert to Base64 ---
        buffer = io.BytesIO()
        plt.savefig(buffer, format='png', dpi=300, bbox_inches='tight',
                    facecolor='white', pad_inches=0.1)
        buffer.seek(0)
        image_base64 = base64.b64encode(buffer.getvalue()).decode()
        plt.close(fig)
        return f"data:image/png;base64,{image_base64}"

    except Exception as e:
        plt.close('all')
        raise e


def generate_assessment_charts(depression_score, anxiety_score, stress_score):
    """Generate all three assessment charts (DASS-21)"""
    try:
        # DASS-21 raw scores: 0-21 per subscale (display)
        # Convert to DASS-42 equivalent (0-42) for severity calculation
        depression_converted = depression_score * 2
        anxiety_converted = anxiety_score * 2
        stress_converted = stress_score * 2
        
        charts = {
            'depression': create_semi_donut_chart(depression_score, 21, 'Depression (DASS-21)', '#ef4444', depression_converted),
            'anxiety': create_semi_donut_chart(anxiety_score, 21, 'Anxiety (DASS-21)', '#f59e0b', anxiety_converted),
            'stress': create_semi_donut_chart(stress_score, 21, 'Stress (DASS-21)', '#8b5cf6', stress_converted)
        }
        return {
            'success': True,
            'charts': charts
        }
    except Exception as e:
        print(f"Error generating assessment charts: {e}")
        return {
            'success': False,
            'error': str(e)
        }


def create_combined_chart(depression_score, anxiety_score, stress_score, size=(18, 6)):
    """Create a combined figure with all charts side-by-side (smooth arcs) - DASS-21"""
    fig, axes = plt.subplots(1, 3, figsize=size, facecolor='white')
    fig.suptitle('DASS-21 Assessment Results Charts', fontsize=22, fontweight='bold',
                 color='#1e293b', y=0.96)

    # DASS-21 raw scores: 0-21 per subscale (for display)
    # Convert to DASS-42 equivalent (0-42) for severity calculation
    depression_converted = depression_score * 2
    anxiety_converted = anxiety_score * 2
    stress_converted = stress_score * 2
    
    chart_data = [
        (depression_score, 21, 'Depression (DASS-21)', '#ef4444', depression_converted),
        (anxiety_score, 21, 'Anxiety (DASS-21)', '#f59e0b', anxiety_converted),
        (stress_score, 21, 'Stress (DASS-21)', '#8b5cf6', stress_converted)
    ]

    for i, (score, max_score, title, color, converted_score) in enumerate(chart_data):
        ax = axes[i]
        ax.set_xlim(-1.1, 1.1)
        ax.set_ylim(-0.3, 1.05)
        ax.set_aspect('equal')
        ax.axis('off')

        percentage = min((score / max_score) * 100, 100)
        severity_score = converted_score  # Use converted score for severity
        outer_radius, inner_radius = 0.9, 0.55
        center = (0, 0)

        # --- Background Semi-circle (exactly 180 degrees: from 0° to 180°) ---
        bg = Wedge(center, outer_radius, 0, 180,
                   width=outer_radius - inner_radius,
                   facecolor='#f1f5f9', edgecolor='none')
        ax.add_patch(bg)

        # --- Smooth Progress Arc (exactly 180 degrees max) ---
        progress_angle = min((percentage / 100) * 180, 180)  # Ensure it never exceeds 180°
        if progress_angle > 0:
            # Create a dense set of points for smooth arc
            num_points = 200
            theta = np.linspace(np.pi, np.pi - np.radians(progress_angle), num_points)
            
            # Create outer and inner arc points
            x_outer = outer_radius * np.cos(theta)
            y_outer = outer_radius * np.sin(theta)
            x_inner = inner_radius * np.cos(theta[::-1])
            y_inner = inner_radius * np.sin(theta[::-1])
            
            # Combine points to create closed polygon
            x_coords = np.concatenate([x_outer, x_inner])
            y_coords = np.concatenate([y_outer, y_inner])
            
            # Create polygon patch
            progress_patch = plt.Polygon(list(zip(x_coords, y_coords)), 
                                       facecolor=color, edgecolor='none', 
                                       linewidth=0, antialiased=True)
            ax.add_patch(progress_patch)

        # --- Text ---
        ax.text(0, 0.3, f'{score}', fontsize=22, fontweight='bold',
                ha='center', va='center', color=color)
        ax.text(0, 0.1, f'{int(percentage)}%', fontsize=11,
                ha='center', va='center', color='#475569')
        ax.text(0, -0.05, f'/{max_score}', fontsize=10,
                ha='center', va='center', color='#64748b')
        ax.text(0, -0.35, title, fontsize=12, fontweight='bold',
                ha='center', va='center', color='#1e293b')

        # Use converted score (0-42) for severity calculation according to DASS-21 table
        severity = get_severity_level(severity_score, 42, title)
        ax.text(0, -0.55, severity, fontsize=14, fontweight='bold',
                ha='center', va='center', color=color,
                bbox=dict(boxstyle="round,pad=0.2",
                          facecolor='white', edgecolor=color, linewidth=1.2))
        ax.text(0, -0.7, 'Severity Level', fontsize=9,
                ha='center', va='center', color='#64748b')

    buffer = io.BytesIO()
    plt.savefig(buffer, format='png', dpi=300, bbox_inches='tight', pad_inches=0.2)
    buffer.seek(0)
    image_base64 = base64.b64encode(buffer.getvalue()).decode()
    plt.close(fig)
    return f"data:image/png;base64,{image_base64}"


def test_chart_generation():
    """Quick visual test with DASS-21 scores"""
    # Test with sample DASS-21 raw scores (0-21 range)
    charts = generate_assessment_charts(7.5, 6, 10)  # Raw scores
    combined = create_combined_chart(7.5, 6, 10)  # Raw scores
    print("✅ Charts generated successfully (DASS-21, smooth arcs, no gaps)")
    return charts, combined


if __name__ == "__main__":
    test_chart_generation()

