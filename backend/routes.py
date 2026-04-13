from fastapi import APIRouter, UploadFile, File, HTTPException
from pydantic import BaseModel
import pandas as pd
import io
from collections import Counter
from ml_service import ml_service

router = APIRouter()

class TextRequest(BaseModel):
    text: str

csv_columns = ['target', 'ids', 'date', 'flag', 'user', 'text']

@router.post("/upload")
async def upload_csv(file: UploadFile = File(...)):
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="Only CSV files allowed")
    
    content = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(content), names=csv_columns, encoding='latin-1')
        df['text'] = df['text'].astype(str)
        preview = df.head(5).to_dict(orient="records")
        return {"status": "success", "preview": preview, "total_rows": len(df)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error parsing CSV: {e}")

@router.post("/predict")
async def predict_text(request: TextRequest):
    return ml_service.predict(request.text)

@router.post("/predict-batch")
async def predict_batch(file: UploadFile = File(...)):
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="Only CSV files allowed")

    content = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(content), names=csv_columns, encoding='latin-1')
        df_results = ml_service.batch_predict(df)
        
        # Keep only required columns
        columns_to_keep = ['ids', 'date', 'user', 'text', 'prediction', 'confidence']
        # If model loading failed and returned unmodified df, some columns might be missing
        if 'prediction' not in df_results:
            df_results['prediction'] = 'neutral'
            df_results['confidence'] = 0.0

        results_list = df_results[columns_to_keep].head(500).to_dict(orient="records") # limit for payload size
        
        # Aggregate sentiment stats
        stats = df_results['prediction'].value_counts().to_dict()
        
        # Time series data
        ts_data = []
        try:
            df_results['date_parsed'] = pd.to_datetime(df_results['date'], errors='coerce')
            df_results['date_str'] = df_results['date_parsed'].dt.strftime('%Y-%m-%d')
            ts_df = df_results.groupby(['date_str', 'prediction']).size().unstack(fill_value=0)
            for col in ['positive', 'negative', 'neutral']:
                if col not in ts_df.columns:
                    ts_df[col] = 0
            ts_data = ts_df.reset_index().to_dict(orient='records')
        except:
            pass

        # Wordcloud Data
        text_series = df_results['text'].dropna().astype(str).tolist()
        all_text = " ".join(text_series)
        
        # We can run basic preprocessing to get words
        tokens = ml_service.preprocessor.tokenize(ml_service.preprocessor.clean_text(all_text))
        tokens = ml_service.preprocessor.remove_stopwords(tokens)
        word_counts = Counter(tokens).most_common(100)
        wordcloud_data = [{"text": w[0], "value": w[1]} for w in word_counts]

        return {
            "results": results_list, 
            "stats": stats,
            "time_series": ts_data,
            "wordcloud": wordcloud_data,
            "total_processed": len(df_results)
        }

    except Exception as e:
         raise HTTPException(status_code=500, detail=str(e))

@router.get("/stats")
async def get_stats():
    # Placeholder if you want generic stats without upload
    return {"message": "Use /predict-batch to get stats for a file"}
