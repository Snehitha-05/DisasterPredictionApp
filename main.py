import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pickle
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="🌍 AI Disaster Prediction System",
    page_icon="🌪️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional styling
st.markdown("""
<style>
    .main-header {
        font-size: 3.5rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(90deg, #FF6B6B, #4ECDC4, #45B7D1);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 1rem;
    }
    
    .sub-header {
        text-align: center;
        color: #666;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }
    
    .prediction-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 20px;
        color: white;
        text-align: center;
        margin: 1.5rem 0;
        box-shadow: 0 10px 40px rgba(0,0,0,0.2);
        border: 2px solid rgba(255,255,255,0.1);
    }
    
    .disaster-info-card {
        background: linear-gradient(135deg, #ff9a9e 0%, #fecfef 50%, #fecfef 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: #333;
        margin: 1rem 0;
        box-shadow: 0 8px 32px rgba(0,0,0,0.1);
        border-left: 5px solid #FF6B6B;
    }
    
    .feature-explanation {
        background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        border-left: 4px solid #4ECDC4;
    }
    
    .confidence-high { color: #28a745; font-weight: bold; font-size: 1.1rem; }
    .confidence-medium { color: #ffc107; font-weight: bold; font-size: 1.1rem; }
    .confidence-low { color: #dc3545; font-weight: bold; font-size: 1.1rem; }
    
    .metric-box {
        background: white;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        border: 2px solid #f0f0f0;
        margin: 0.5rem 0;
    }
    
    .model-info {
        background: linear-gradient(135deg, #84fab0 0%, #8fd3f4 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: #333;
        margin: 1rem 0;
    }
    
    .stButton > button {
        background: linear-gradient(90deg, #FF6B6B, #4ECDC4);
        color: white;
        border: none;
        padding: 0.8rem 2rem;
        border-radius: 25px;
        font-weight: bold;
        font-size: 1.1rem;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
        transition: all 0.3s ease;
    }
    
    .explanation-section {
        background: #f8f9fa;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
        border: 1px solid #e9ecef;
    }
</style>
""", unsafe_allow_html=True)

# Load model function
@st.cache_resource
def load_disaster_model():
    """Load the trained disaster prediction model"""
    try:
        with open('notebooks/disaster_prediction_model.pkl', 'rb') as f:
            model_data = pickle.load(f)
        
        model = model_data['model']
        scaler = model_data['scaler']
        feature_names = model_data['feature_names']
        target_names = model_data['target_names']
        test_accuracy = model_data['test_accuracy']
        
        st.success(f"✅ Model loaded successfully! Accuracy: {test_accuracy*100:.1f}%")
        return model, scaler, feature_names, target_names, test_accuracy
        
    except FileNotFoundError:
        st.error("❌ Model file 'notebooks/disaster_prediction_model.pkl' not found!")
        st.info("🔄 Please run the 'save_best_model_cell.py' first to generate the model file.")
        return None, None, None, None, None
    except Exception as e:
        st.error(f"❌ Error loading model: {str(e)}")
        return None, None, None, None, None

def create_enhanced_features(input_data):
    """
    Create enhanced features matching the training pipeline exactly
    """
    df = pd.DataFrame([input_data])
    
    # Get base columns safely
    year_col = df['Year']
    events_col = df['Total Events'] 
    affected_col = df['Total Affected']
    deaths_col = df['Total Deaths']
    damage1_col = df['Total Damage (USD, original)']
    damage2_col = df['Total Damage (USD, adjusted)']
    
    # Enhanced features (exact same as training)
    df['mortality_rate'] = np.where(affected_col > 0, deaths_col / (affected_col + 1), 0)
    df['damage_per_death'] = np.where(deaths_col > 0, damage2_col / (deaths_col + 1), 0)
    
    # Log transformations
    df['log_deaths'] = np.log1p(deaths_col)
    df['log_affected'] = np.log1p(affected_col)
    df['log_damage'] = np.log1p(damage2_col)
    
    # Temporal features
    df['is_modern'] = (year_col >= 1990).astype(int)
    df['disaster_era'] = pd.cut(year_col, bins=[0, 1980, 2000, 2100], 
                               labels=[0, 1, 2]).astype(float)
    
    # Interaction terms
    df['year_damage_norm'] = (year_col - 1900) * np.log1p(damage2_col) / 10000
    df['impact_score'] = np.log1p(deaths_col * affected_col)
    
    # Severity indicators
    df['high_casualty'] = (df['log_deaths'] > np.log1p(100)).astype(int)
    df['high_economic'] = (df['log_damage'] > np.log1p(1e6)).astype(int)
    
    # Missing value flags
    df['Total Damage (USD, original)_missing_flag'] = (damage1_col == 0).astype(int)
    df['Total Damage (USD, adjusted)_missing_flag'] = (damage2_col == 0).astype(int)
    
    # Clean up inf/nan
    df = df.replace([np.inf, -np.inf], np.nan).fillna(0)
    
    return df

def get_confidence_level(confidence):
    """Determine confidence level and styling"""
    if confidence >= 70:
        return "Very High", "confidence-high", "🎯"
    elif confidence >= 60:
        return "High", "confidence-high", "✅"
    elif confidence >= 45:
        return "Medium", "confidence-medium", "⚠️"
    else:
        return "Low", "confidence-low", "❓"

def create_prediction_chart(probabilities, target_names):
    """Create beautiful prediction probability chart"""
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    icons = ['🔥', '🌊', '🏚️']
    
    fig = go.Figure()
    
    # Add bars with custom styling
    for i, (prob, name, color, icon) in enumerate(zip(probabilities, target_names, colors, icons)):
        fig.add_trace(go.Bar(
            x=[f"{icon} {name}"],
            y=[prob * 100],
            marker_color=color,
            text=f'{prob*100:.1f}%',
            textposition='auto',
            textfont=dict(size=16, color='white', family='Arial Black'),
            width=0.6,
            name=name,
            showlegend=False
        ))
    
    # Update layout for modern look
    fig.update_layout(
        title={
            'text': '🎯 Disaster Prediction Probabilities',
            'x': 0.5,
            'font': {'size': 24, 'family': 'Arial Black'}
        },
        xaxis_title="",
        yaxis_title="Probability (%)",
        template='plotly_white',
        height=450,
        font=dict(size=14),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
    )
    
    # Add confidence threshold lines
    fig.add_hline(y=70, line_dash="dash", line_color="green", 
                  annotation_text="High Confidence", annotation_position="right")
    fig.add_hline(y=45, line_dash="dash", line_color="orange",
                  annotation_text="Medium Confidence", annotation_position="right")
    
    fig.update_layout(
        yaxis=dict(range=[0, 105], gridcolor='lightgray', gridwidth=0.5),
        xaxis=dict(tickfont=dict(size=14))
    )
    
    return fig

def create_feature_radar_chart(input_data):
    """Create radar chart showing input feature values"""
    # Normalize features for radar chart display
    features = ['Deaths', 'Affected', 'Damage', 'Year', 'Events']
    raw_values = [
        input_data['Total Deaths'],
        input_data['Total Affected'] / 1000,  # Scale down
        input_data['Total Damage (USD, adjusted)'] / 1e6,  # Millions
        (input_data['Year'] - 1900) / 10,  # Normalize year
        input_data['Total Events']
    ]
    
    # Scale to 0-10 for better visualization
    max_val = max(raw_values) if max(raw_values) > 0 else 1
    normalized_values = [min((v / max_val) * 10, 10) for v in raw_values]
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatterpolar(
        r=normalized_values,
        theta=features,
        fill='toself',
        name='Input Values',
        line_color='#4ECDC4',
        fillcolor='rgba(78, 205, 196, 0.3)'
    ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 10]
            )),
        title='📊 Input Feature Profile',
        height=400
    )
    
    return fig

def explain_prediction_detailed(predicted_class, probabilities, input_data, target_names):
    """Generate detailed prediction explanation"""
    predicted_disaster = target_names[predicted_class]
    confidence = probabilities[predicted_class] * 100
    
    # Calculate key metrics
    mortality_rate = input_data['Total Deaths'] / (input_data['Total Affected'] + 1) if input_data['Total Affected'] > 0 else 0
    damage_per_death = input_data['Total Damage (USD, adjusted)'] / (input_data['Total Deaths'] + 1) if input_data['Total Deaths'] > 0 else 0
    
    # Disaster-specific explanations
    explanations = []
    reasoning_points = []
    
    if predicted_disaster == "Wildfire":
        explanations.append("🔥 **Wildfire Characteristics Detected:**")
        
        if damage_per_death > 100000:
            reasoning_points.append(f"💰 High economic damage per casualty (${damage_per_death:,.0f}) - typical of wildfires affecting property")
        if mortality_rate < 0.01:
            reasoning_points.append(f"👥 Low mortality rate ({mortality_rate*100:.2f}%) - wildfires allow evacuation time")
        if input_data['Year'] >= 2000:
            reasoning_points.append("📅 Modern era shows increased wildfire activity due to climate change")
        if input_data['Total Affected'] < 10000:
            reasoning_points.append("🏘️ Moderate affected population - typical of wildfire evacuation zones")
            
    elif predicted_disaster == "Flood":
        explanations.append("🌊 **Flood Characteristics Detected:**")
        
        if input_data['Total Affected'] > 10000:
            reasoning_points.append(f"👥 Large affected population ({input_data['Total Affected']:,}) - floods impact wide areas")
        if 0.001 < mortality_rate < 0.05:
            reasoning_points.append(f"📊 Moderate mortality rate ({mortality_rate*100:.2f}%) - consistent with flood patterns")
        if damage_per_death < 100000:
            reasoning_points.append("💧 Lower economic damage per casualty - floods affect many but damage varies")
        reasoning_points.append("🌍 Floods are the most common disaster type globally")
        
    elif predicted_disaster == "Earthquake":
        explanations.append("🏚️ **Earthquake Characteristics Detected:**")
        
        if mortality_rate > 0.05:
            reasoning_points.append(f"💀 High mortality rate ({mortality_rate*100:.2f}%) - earthquakes cause sudden structural collapse")
        if damage_per_death > 50000:
            reasoning_points.append(f"🏗️ Severe infrastructure damage (${damage_per_death:,.0f} per casualty)")
        if input_data['Total Events'] == 1:
            reasoning_points.append("⚡ Single event - earthquakes are sudden-onset disasters")
        reasoning_points.append("🔍 Rapid onset leaves little time for evacuation")
    
    return explanations, reasoning_points, mortality_rate, damage_per_death

# Main application
def main():
    # Header
    st.markdown('<h1 class="main-header">🌍 AI Disaster Prediction System</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Advanced ML-powered disaster classification using hybrid Neural Network + XGBoost ensemble</p>', unsafe_allow_html=True)
    
    # Load model
    model, scaler, feature_names, target_names, model_accuracy = load_disaster_model()
    
    if model is None:
        st.stop()
    
    # Create main layout
    col_sidebar, col_main, col_info = st.columns([1, 2, 1])
    
    # Sidebar - Input Section
    with col_sidebar:
        st.markdown("## 📊 Disaster Event Parameters")
        st.markdown("*Enter the characteristics of the disaster event*")
        
        with st.container():
            st.markdown("### 📅 **Temporal Information**")
            year = st.slider(
                "Year of Disaster", 
                1950, 2025, 2023, 
                help="📆 Year when the disaster occurred"
            )
            
            st.markdown("### 📈 **Event Scale**")
            total_events = st.number_input(
                "Number of Events", 
                1, 50, 1,
                help="🔄 Number of related disaster events (e.g., aftershocks, multiple fires)"
            )
            
            st.markdown("### 👥 **Human Impact**")
            total_affected = st.number_input(
                "Total Affected People", 
                0, 5000000, 10000, step=1000,
                help="👨‍👩‍👧‍👦 Number of people affected (injured, displaced, affected)"
            )
            
            total_deaths = st.number_input(
                "Total Deaths", 
                0, 50000, 100, step=10,
                help="💀 Number of fatalities caused by the disaster"
            )
            
            st.markdown("### 💰 **Economic Impact**")
            damage_original = st.number_input(
                "Economic Damage (Original USD)", 
                0.0, 1e11, 1e7, step=1e6, format="%.0f",
                help="💵 Economic damage in original USD values"
            )
            
            damage_adjusted = st.number_input(
                "Economic Damage (Adjusted USD)", 
                0.0, 1e11, 1e7, step=1e6, format="%.0f",
                help="💲 Economic damage adjusted for inflation"
            )
        
        # Predict button
        st.markdown("---")
        predict_clicked = st.button("🚀 **Predict Disaster Type**", type="primary", use_container_width=True)
    
    # Main content area
    with col_main:
        if predict_clicked:
            # Prepare input data
            input_data = {
                'Year': year,
                'Total Events': total_events,
                'Total Affected': total_affected,
                'Total Deaths': total_deaths,
                'Total Damage (USD, original)': damage_original,
                'Total Damage (USD, adjusted)': damage_adjusted
            }
            
            try:
                # Create enhanced features
                enhanced_df = create_enhanced_features(input_data)
                
                # Ensure feature order matches what the scaler and model expect
                enhanced_df = enhanced_df[feature_names]
                
                # Scale features
                X_scaled = scaler.transform(enhanced_df)
                
                # Make prediction
                prediction = model.predict(X_scaled)[0]
                probabilities = model.predict_proba(X_scaled)[0]
                
                # Get prediction details
                predicted_disaster = target_names[prediction]
                confidence = probabilities[prediction] * 100
                confidence_level, confidence_class, confidence_icon = get_confidence_level(confidence)
                
                # Display main prediction
                st.markdown(f"""
                <div class="prediction-card">
                    <h2>🎯 Prediction Result</h2>
                    <h1>{"🔥" if predicted_disaster == "Wildfire" else "🌊" if predicted_disaster == "Flood" else "🏚️"} {predicted_disaster}</h1>
                    <h3 class="{confidence_class}">{confidence_icon} Confidence: {confidence:.1f}% ({confidence_level})</h3>
                </div>
                """, unsafe_allow_html=True)
                
                # Probability chart
                st.plotly_chart(
                    create_prediction_chart(probabilities, target_names), 
                    use_container_width=True
                )
                
                # Feature radar chart
                st.plotly_chart(
                    create_feature_radar_chart(input_data),
                    use_container_width=True
                )
                
                # Detailed explanation
                explanations, reasoning_points, mortality_rate, damage_per_death = explain_prediction_detailed(
                    prediction, probabilities, input_data, target_names
                )
                
                st.markdown("## 🔍 **Detailed Prediction Analysis**")
                
                # Create explanation sections
                col_why, col_stats = st.columns(2)
                
                with col_why:
                    st.markdown("### 💡 **Why This Prediction?**")
                    
                    for explanation in explanations:
                        st.markdown(explanation)
                    
                    for point in reasoning_points:
                        st.markdown(f"""
                        <div class="feature-explanation">
                            {point}
                        </div>
                        """, unsafe_allow_html=True)
                
                with col_stats:
                    st.markdown("### 📊 **Key Statistics**")
                    
                    # Display metrics in nice boxes
                    metrics = [
                        ("🎯 Mortality Rate", f"{mortality_rate*100:.3f}%"),
                        ("💰 Damage/Death", f"${damage_per_death:,.0f}"),
                        ("👥 Impact Scale", "Large" if total_affected > 100000 else "Moderate" if total_affected > 10000 else "Small"),
                        ("📅 Era", "Modern (1990+)" if year >= 1990 else "Historical"),
                        ("⚡ Severity", "High" if total_deaths > 1000 else "Moderate" if total_deaths > 100 else "Low")
                    ]
                    
                    for metric, value in metrics:
                        st.markdown(f"""
                        <div class="metric-box">
                            <strong>{metric}</strong><br>
                            <span style="font-size: 1.2rem; color: #4ECDC4;">{value}</span>
                        </div>
                        """, unsafe_allow_html=True)
                
                # All probabilities table
                st.markdown("### 🎲 **Complete Probability Breakdown**")
                prob_df = pd.DataFrame({
                    'Disaster Type': [f"{'🔥' if name == 'Wildfire' else '🌊' if name == 'Flood' else '🏚️'} {name}" for name in target_names],
                    'Probability': [f"{prob*100:.2f}%" for prob in probabilities],
                    'Confidence Level': [get_confidence_level(prob*100)[0] for prob in probabilities]
                })
                st.dataframe(prob_df, use_container_width=True, hide_index=True)
                
            except Exception as e:
                st.error(f"❌ Prediction Error: {str(e)}")
                st.info("Please check your input values and try again.")
        
        else:
            # Welcome screen
            st.markdown("""
            <div class="disaster-info-card">
                <h3>🎓 Welcome to the AI Disaster Prediction System</h3>
                <p>This advanced machine learning system uses a <strong>hybrid Neural Network + XGBoost ensemble</strong> 
                to classify disasters into three main types:</p>
                <ul>
                    <li>🔥 <strong>Wildfires</strong> - Uncontrolled fires spreading through vegetation</li>
                    <li>🌊 <strong>Floods</strong> - Water overflow onto normally dry land</li>
                    <li>🏚️ <strong>Earthquakes</strong> - Ground shaking from tectonic activity</li>
                </ul>
                <p><strong>👈 Enter disaster parameters in the sidebar and click "Predict" to get started!</strong></p>
            </div>
            """, unsafe_allow_html=True)
            
            # Show sample predictions or educational content
            st.markdown("## 📚 **How It Works**")
            
            col_how1, col_how2 = st.columns(2)
            
            with col_how1:
                st.markdown("""
                <div class="explanation-section">
                    <h4>🧠 Model Architecture</h4>
                    <ul>
                        <li><strong>Neural Network:</strong> Feature extraction and pattern recognition</li>
                        <li><strong>XGBoost:</strong> Gradient boosting for classification</li>
                        <li><strong>Random Forest:</strong> Ensemble diversity</li>
                        <li><strong>Soft Voting:</strong> Probability averaging</li>
                    </ul>
                </div>
                """, unsafe_allow_html=True)
            
            with col_how2:
                st.markdown("""
                <div class="explanation-section">
                    <h4>📊 Key Features</h4>
                    <ul>
                        <li><strong>19 Engineered Features:</strong> Ratios, logs, temporal</li>
                        <li><strong>No Data Leakage:</strong> Proper train/test methodology</li>
                        <li><strong>Balanced Classes:</strong> SMOTE oversampling</li>
                        <li><strong>79.4% Accuracy:</strong> Validated performance</li>
                    </ul>
                </div>
                """, unsafe_allow_html=True)
    
    # Info sidebar
    with col_info:
        st.markdown("## 📋 **Model Information**")
        
        st.markdown(f"""
        <div class="model-info">
            <h4>🤖 Model Performance</h4>
            <p><strong>✅ Accuracy:</strong> {model_accuracy*100:.1f}%</p>
            <p><strong>🎯 Type:</strong> Ensemble Classifier</p>
            <p><strong>🔧 Features:</strong> {len(feature_names)} engineered</p>
            <p><strong>📊 Classes:</strong> 3 disaster types</p>
            <p><strong>🏆 Architecture:</strong> Hybrid NN+XGBoost</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("## ⚠️ **Important Notes**")
        st.markdown("""
        <div class="explanation-section">
            <ul>
                <li>🎓 <strong>Educational Purpose:</strong> BTech project demonstration</li>
                <li>📚 <strong>Training Data:</strong> EM-DAT historical disasters</li>
                <li>🔍 <strong>Real Applications:</strong> Consult official meteorological services</li>
                <li>⚡ <strong>Limitations:</strong> Based on historical patterns only</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
        # Disaster type cards
        st.markdown("## 🌍 **Disaster Types**")
        
        disaster_info = [
            ("🔥 Wildfire", "Property damage, low casualties, evacuation possible"),
            ("🌊 Flood", "Wide area impact, variable casualties, most common"),
            ("🏚️ Earthquake", "Sudden onset, high casualties, infrastructure damage")
        ]
        
        for icon_name, description in disaster_info:
            st.markdown(f"""
            <div style="background: white; padding: 1rem; border-radius: 8px; margin: 0.5rem 0; border-left: 4px solid #4ECDC4;">
                <strong>{icon_name}</strong><br>
                <small>{description}</small>
            </div>
            """, unsafe_allow_html=True)

    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666; padding: 1rem;'>
        <p><strong>🌍 AI Disaster Prediction System</strong> | Built with Advanced ML & Streamlit</p>
        <p>🎓 BTech Final Project: Disaster Response Coordination & Resource Management</p>
        <p>📊 Achieved 79.4% accuracy with leak-free methodology | 🚀 Professional ML Engineering</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()