import React, { useState } from 'react';
import { UploadCloud } from 'lucide-react';
import api from '../api';

export default function FileUpload({ onUploadComplete }) {
  const [file, setFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const handleFileChange = (e) => {
    if (e.target.files[0]) {
      setFile(e.target.files[0]);
    }
  };

  const handleUpload = async () => {
    if (!file) return;
    setLoading(true);
    setError(null);

    const formData = new FormData();
    formData.append('file', file);

    try {
      // First preview and validate
      const resPreview = await api.post('/upload', formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      });
      
      // Then actually run prediction
      const resPredict = await api.post('/predict-batch', formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      });

      onUploadComplete(resPredict.data);
    } catch (err) {
      setError(err.response?.data?.detail || err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="glow-panel rounded-xl p-8">
      <h3 className="text-xl tracking-widest uppercase font-semibold mb-6 text-secondary flex items-center justify-center gap-3">
        <UploadCloud className="w-6 h-6" /> Data Uplink Interface
      </h3>
      {loading ? (
        <div className="w-full mt-6">
          <div className="flex justify-between items-center mb-3">
            <span className="text-secondary font-medium tracking-widest text-xs uppercase animate-pulse">Establishing neural uplink... Analyzing metrics...</span>
          </div>
          <div className="loading-bar-container">
            <div className="loading-bar"></div>
          </div>
        </div>
      ) : (
        <div className="flex flex-col sm:flex-row gap-6 items-center justify-center">
          <input 
            type="file" 
            accept=".csv"
            onChange={handleFileChange}
            className="block w-full max-w-sm text-sm text-gray-400
              file:mr-4 file:py-2 file:px-6
              file:rounded-full file:border file:border-secondary
              file:text-sm file:font-semibold file:uppercase file:tracking-wider
              file:bg-black file:text-secondary file:shadow-[0_0_10px_rgba(0,255,255,0.2)]
              hover:file:bg-secondary hover:file:text-black hover:file:shadow-[0_0_15px_rgba(0,255,255,0.6)]
              transition-all"
          />
          <button
            onClick={handleUpload}
            disabled={!file}
            className="w-full sm:w-auto px-8 py-2 bg-transparent border border-accent text-accent hover:bg-accent hover:text-black rounded-lg font-bold tracking-widest uppercase transition-all shadow-[0_0_10px_rgba(255,0,255,0.2)] hover:shadow-[0_0_20px_rgba(255,0,255,0.8)] disabled:opacity-30 disabled:hover:bg-transparent disabled:hover:text-accent disabled:hover:shadow-none"
          >
            Execute Scan
          </button>
        </div>
      )}
      {error && <p className="mt-4 text-sm text-red-500">{error}</p>}
      <p className="mt-4 text-xs text-gray-500 dark:text-gray-400">
        Required CSV headers: target, ids, date, flag, user, text
      </p>
    </div>
  );
}
