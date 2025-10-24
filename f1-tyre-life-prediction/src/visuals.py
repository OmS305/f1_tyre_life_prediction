import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def plot_model_comparison(results_df):
    """Plots a bar chart comparing model R2 scores."""
    plt.figure(figsize=(10, 6))
    sns.barplot(data=results_df, x="R2", y="Model", palette="viridis")
    plt.title("Model Comparison by R-squared ($R^2$) Score", fontsize=16)
    plt.xlabel("R-squared ($R^2$)", fontsize=12)
    plt.ylabel("Model", fontsize=12)
    plt.xlim(0, 1)
    plt.tight_layout()
    plt.savefig("results/model_performance_comparison.png")
    print("Model comparison plot saved to results/model_performance_comparison.png")
    plt.show()

def plot_actual_vs_predicted(y_test, y_pred, model_name):
    """Plots a scatter plot of actual vs. predicted values."""
    plt.figure(figsize=(8, 8))
    sns.scatterplot(x=y_test, y=y_pred, alpha=0.6)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], '--r', linewidth=2)
    plt.title(f"Actual vs. Predicted Tyre Life ({model_name})", fontsize=16)
    plt.xlabel("Actual Tyre Life", fontsize=12)
    plt.ylabel("Predicted Tyre Life", fontsize=12)
    plt.tight_layout()
    plt.savefig(f"results/actual_vs_predicted_{model_name.replace(' ', '_')}.png")
    print(f"Actual vs. Predicted plot for {model_name} saved.")
    plt.show()

def plot_feature_importance(model, feature_names, model_name):
    """Plots feature importance for tree-based models."""
    if hasattr(model, 'feature_importances_'):
        importances = pd.DataFrame({
            'Feature': feature_names,
            'Importance': model.feature_importances_
        }).sort_values('Importance', ascending=False).head(10) # Show top 10

        plt.figure(figsize=(10, 6))
        sns.barplot(data=importances, x='Importance', y='Feature', palette='magma')
        plt.title(f'Top 10 Feature Importances for {model_name}', fontsize=16)
        plt.savefig(f"results/feature_importance_{model_name.replace(' ', '_')}.png")
        print(f"Feature importance plot for {model_name} saved.")
        plt.show()
    else:
        print(f"Note: '{model_name}' does not have a 'feature_importances_' attribute to plot.")