import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
import os
import json
from pathlib import Path
from src.omiverse.logger import logger
import importlib.metadata
from flask import Flask, send_from_directory
import threading

def generate_report(config: dict):
    """
    Generate interactive project reports with Plotly visualizations for MOFA, DIABLO, GNN embeddings, and causal graphs.
    Saves as HTML file with reproducibility manifest.
    """
    try:
        logger.info("Generating interactive report...")

        results_dir = Path("results")
        report_path = results_dir / "omiverse_report.html"

        # Create results directory if it doesn't exist
        results_dir.mkdir(exist_ok=True)

        # Initialize HTML content
        html_content = """
        <!DOCTYPE html>
        <html>
        <head>
            <title>Omiverse Multi-Omic Analysis Report</title>
            <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
        </head>
        <body>
            <h1>Omiverse Multi-Omic Analysis Report</h1>
        """
    except Exception as e:
        logger.error(f"Failed to initialize report generation: {e}")
        raise ValueError(f"Error initializing report generation: {str(e)}. Please check file system permissions.")

        # Add reproducibility manifest
        try:
            manifest = create_reproducibility_manifest(config)
            html_content += f"<h2>Reproducibility Manifest</h2><pre>{json.dumps(manifest, indent=2)}</pre>"
        except Exception as e:
            logger.warning(f"Could not create reproducibility manifest: {e}")
            html_content += "<h2>Reproducibility Manifest</h2><p>Manifest generation failed.</p>"

        # Generate visualizations
        visualizations = []

        # MOFA Factors Visualization
        if (results_dir / "mofa_factors.npy").exists():
            try:
                factors = np.load(results_dir / "mofa_factors.npy")
                fig = create_mofa_plot(factors)
                visualizations.append(("MOFA Factors", fig))
            except Exception as e:
                logger.warning(f"Could not load MOFA factors: {e}")

        # DIABLO Correlations Visualization
        if (results_dir / "diablo_result.rds").exists():
            try:
                # For DIABLO, we'll create a placeholder since loading RDS requires R
                fig = create_diablo_placeholder()
                visualizations.append(("DIABLO Analysis", fig))
            except Exception as e:
                logger.warning(f"Could not create DIABLO visualization: {e}")

        # GNN Embeddings Visualization
        gnn_files = list(results_dir.glob("gnn_embeddings_*.csv"))
        if gnn_files:
            try:
                embeddings_df = pd.read_csv(gnn_files[0])
                fig = create_gnn_embeddings_plot(embeddings_df)
                visualizations.append(("GNN Embeddings", fig))
            except Exception as e:
                logger.warning(f"Could not load GNN embeddings: {e}")

        # Causal Inference Visualization
        if (results_dir / "causal_inference_results.txt").exists():
            try:
                fig = create_causal_graph_placeholder()
                visualizations.append(("Causal Inference", fig))
            except Exception as e:
                logger.warning(f"Could not create causal visualization: {e}")

        # Add visualizations to HTML
        for title, fig in visualizations:
            html_content += f"<h2>{title}</h2>"
            html_content += fig.to_html(full_html=False, include_plotlyjs=False)

        # Close HTML
        html_content += """
        </body>
        </html>
        """

        # Write HTML file
        with open(report_path, 'w') as f:
            f.write(html_content)

        logger.info(f"Report generated and saved to {report_path}")
    except Exception as e:
        logger.error(f"Failed to generate report: {e}")
        raise ValueError(f"Error generating report: {str(e)}. Please check file permissions and result files.")

def create_mofa_plot(factors):
    """Create Plotly visualization for MOFA factors."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Factor Loadings Heatmap", "Factor Variance Explained"))

    # Heatmap of factor loadings (assuming factors shape is [n_samples, n_factors])
    if factors.ndim == 2:
        heatmap = go.Heatmap(z=factors.T, colorscale='RdBu', zmid=0)
        fig.add_trace(heatmap, row=1, col=1)

        # Variance explained (placeholder - in real MOFA, this would be calculated)
        variance_explained = np.var(factors, axis=0)
        bar = go.Bar(x=list(range(len(variance_explained))), y=variance_explained)
        fig.add_trace(bar, row=1, col=2)

    fig.update_layout(height=600, title_text="MOFA Analysis Results")
    return fig

def create_diablo_placeholder():
    """Create placeholder visualization for DIABLO results."""
    fig = go.Figure()
    fig.add_annotation(text="DIABLO correlation analysis results would be visualized here.<br>Loadings and correlations between omics types.",
                       xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
    fig.update_layout(height=400, title_text="DIABLO Analysis Placeholder")
    return fig

def create_gnn_embeddings_plot(embeddings_df):
    """Create Plotly visualization for GNN embeddings."""
    # Use first two embedding dimensions for 2D plot
    emb_cols = [col for col in embeddings_df.columns if col.startswith('emb_')]
    if len(emb_cols) >= 2:
        fig = px.scatter(embeddings_df, x=emb_cols[0], y=emb_cols[1], color='node_label',
                        title="GNN Node Embeddings (2D Projection)")
        fig.update_layout(height=600)
    else:
        fig = go.Figure()
        fig.add_annotation(text="Insufficient embedding dimensions for visualization.",
                           xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
    return fig

def create_causal_graph_placeholder():
    """Create placeholder visualization for causal inference results."""
    fig = go.Figure()
    fig.add_annotation(text="Causal graph visualization would show relationships between variables.<br>Estimated causal effects and confidence intervals.",
                       xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
    fig.update_layout(height=400, title_text="Causal Inference Placeholder")
    return fig

def create_reproducibility_manifest(config):
    """Create reproducibility manifest with package versions and config."""
    try:
        manifest = {
            "project_name": config.get("project_name", "Unknown"),
            "timestamp": pd.Timestamp.now().isoformat(),
            "config": config,
            "package_versions": {}
        }

        # Get versions of key packages
        packages = ["omiverse", "plotly", "pandas", "numpy", "torch", "mofapy2", "rpy2", "scikit-learn", "dowhy"]
        for package in packages:
            try:
                version = importlib.metadata.version(package)
                manifest["package_versions"][package] = version
            except importlib.metadata.PackageNotFoundError:
                manifest["package_versions"][package] = "Not installed"

        return manifest
    except Exception as e:
        logger.error(f"Failed to create reproducibility manifest: {e}")
        return {"error": f"Manifest creation failed: {str(e)}"}

def serve_report(port: int = 5000):
    """
    Start a simple Flask web server to serve the generated HTML report.
    """
    try:
        app = Flask(__name__)

        @app.route('/')
        def index():
            return send_from_directory('results', 'omiverse_report.html')

        @app.route('/<path:filename>')
        def serve_static(filename):
            return send_from_directory('results', filename)

        logger.info(f"Starting web server on http://localhost:{port}")
        logger.info("Press Ctrl+C to stop the server")

        # Run the server in a separate thread to avoid blocking
        server_thread = threading.Thread(target=lambda: app.run(host='0.0.0.0', port=port, debug=False))
        server_thread.daemon = True
        server_thread.start()

        # Keep the main thread alive
        try:
            server_thread.join()
        except KeyboardInterrupt:
            logger.info("Web server stopped")
    except Exception as e:
        logger.error(f"Failed to start web server: {e}")
        raise ValueError(f"Error starting web server: {str(e)}. Please check if port {port} is available.")