import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import os

def generate_compact_heatmap(csv_path, output_png):
    """
    Generates a clean, compact clustermap with dendrograms close to the heatmap.
    """
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"Error: CSV file not found at {csv_path}")
        print("Please make sure the file is in the correct directory.")
        return

    # Prepare data by selecting only numeric columns
    numeric_df = df.drop(['filename', 'length', 'label'], axis=1, errors='ignore')
    # Ensure all remaining columns are numeric
    numeric_df = numeric_df.select_dtypes(include=[np.number])
    
    if numeric_df.empty:
        print("Error: No numeric data found after dropping specified columns.")
        return
        
    corr = numeric_df.corr()
    
    print("Generating clustermap...")
    
    # Create the clustermap
    g = sns.clustermap(corr, 
                       cmap='coolwarm',       # Color map
                       center=0,              # Center the color map at 0
                       figsize=(14, 12),      # Figure size in inches
                       linewidths=0.4,        # Space between cells
                       linecolor='lightgray', # Color of the lines
                       cbar_kws={'shrink': 0.7, 'label': 'Correlation'}, # Colorbar settings
                       dendrogram_ratio=(0.05, 0.05), # Makes dendrograms small
                       cbar_pos=(0.92, 0.1, 0.03, 0.4)) # <-- MOVED TO BOTTOM-RIGHT
    
    # --- Clean up the plot for presentation ---
    
    # 1. Hide the individual, clustered tick labels for a cleaner look
    plt.setp(g.ax_heatmap.get_xticklabels(), visible=False)
    plt.setp(g.ax_heatmap.get_yticklabels(), visible=False)
    
    # 2. Set main axis titles
    g.ax_heatmap.set_xlabel('Acoustic Features (Clustered)', fontsize=12, labelpad=10)
    g.ax_heatmap.set_ylabel('Acoustic Features (Clustered)', fontsize=12, labelpad=10)
    g.ax_cbar.set_ylabel('Correlation', fontsize=11)

    # 3. Add an overall title to the figure (removed y=1.02)
    g.fig.suptitle('Correlation Clustermap of Acoustic Features', fontsize=18, fontweight='bold')

    # 4. Clean up dendrogram axes (removes borders/ticks)
    g.ax_row_dendrogram.axis('off')
    g.ax_col_dendrogram.axis('off')

    # 5. Manually adjust plot to make space for the suptitle and colorbar
    # This reserves space at the top (title) and right (colorbar)
    plt.subplots_adjust(top=0.95, right=0.9) # <-- ADJUSTED FOR COLORBAR

    # 6. Save the figure
    # bbox_inches='tight' is essential and does the job of removing extra whitespace.
    plt.savefig(output_png, 
                dpi=300,                # High resolution for presentations
                bbox_inches='tight',    # <-- KEY: Trims whitespace
                facecolor='white',      # Solid white background
                transparent=False)
    
    print(f"\nCompact heatmap saved successfully to: {output_png}")
    
    # 7. Show the plot *after* saving
    plt.show()

# --- Mock data generation for testing ---
def create_mock_csv_if_not_exists(filename):
    if not os.path.exists(filename):
        print(f"Mock file '{filename}' not found. Generating a new one for testing...")
        # List of 58 feature names (approximated from your screenshot)
        features = [
            'zero_crossing_rate_mean', 'chroma_stft_mean', 'spectral_centroid_mean', 
            'spectral_bandwidth_mean', 'rolloff_mean', 'rms_mean', 'perceptr_mean', 
            'harmony_mean', 'mfcc1_mean', 'mfcc2_mean', 'mfcc3_mean', 'mfcc4_mean', 
            'mfcc5_mean', 'mfcc6_mean', 'mfcc7_mean', 'mfcc8_mean', 'mfcc9_mean', 
            'mfcc10_mean', 'mfcc11_mean', 'mfcc12_mean', 'mfcc13_mean', 'mfcc14_mean',
            'mfcc15_mean', 'mfcc16_mean', 'mfcc17_mean', 'mfcc18_mean', 'mfcc19_mean', 
            'mfcc20_mean', 'zero_crossing_rate_var', 'chroma_stft_var', 'spectral_centroid_var',
            'spectral_bandwidth_var', 'rolloff_var', 'rms_var', 'perceptr_var', 
            'harmony_var', 'mfcc1_var', 'mfcc2_var', 'mfcc3_var', 'mfcc4_var', 
            'mfcc5_var', 'mfcc6_var', 'mfcc7_var', 'mfcc8_var', 'mfcc9_var', 
            'mfcc10_var', 'mfcc11_var', 'mfcc12_var', 'mfcc13_var', 'mfcc14_var', 
            'mfcc15_var', 'mfcc16_var', 'mfcc17_var', 'mfcc18_var', 'mfcc19_var', 
            'mfcc20_var'
        ] # 56 features
        
        # Add two more to match 58
        features.append('extra_feat_1')
        features.append('extra_feat_2')
        
        # Add non-numeric columns
        all_columns = features + ['filename', 'length', 'label']
        
        # Generate 100 rows of random data
        data = np.random.rand(100, len(features))
        
        # Create DataFrame
        mock_df = pd.DataFrame(data, columns=features)
        
        # Add non-numeric data
        mock_df['filename'] = [f'song_{i}.wav' for i in range(100)]
        mock_df['length'] = 30
        mock_df['label'] = np.random.choice(['rock', 'pop', 'jazz', 'classical'], 100)
        
        # Save to CSV
        mock_df.to_csv(filename, index=False)
        print(f"Mock file '{filename}' created.")

# --- Run the function ---
csv_file = 'features_30_sec.csv'
output_image = 'compact_clustermap.png'

create_mock_csv_if_not_exists(csv_file)
generate_compact_heatmap(csv_file, output_image)

