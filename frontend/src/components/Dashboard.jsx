import React, { useState } from 'react';
import FileUpload from './FileUpload';
import SentimentPieChart from './SentimentPieChart';
import TimeSeriesChart from './TimeSeriesChart';
import { Activity, BarChart2, AlertCircle } from 'lucide-react';

export default function Dashboard() {
  const [data, setData] = useState(null);

  return (
    <div className="max-w-7xl mx-auto space-y-8">
      
      {/* Top Banner / Upload only */}
      <div className="w-full max-w-2xl mx-auto">
        <FileUpload onUploadComplete={(res) => setData(res)} />
      </div>

      {data && (
        <div className="animate-fade-in space-y-8">
          {/* Quick Stats */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            <div className="glow-panel rounded-xl p-6 border-l-4 border-indigo-500 flex items-center gap-4 transform hover:scale-105 transition-transform cursor-default">
              <div className="p-3 bg-indigo-500/20 rounded-full shadow-[0_0_15px_rgba(99,102,241,0.5)]">
                <Activity className="text-indigo-400 w-6 h-6" />
              </div>
              <div>
                <p className="text-gray-400 text-xs tracking-widest uppercase font-medium">Total Processed</p>
                <p className="text-3xl font-bold text-white text-shadow-glow">{data.total_processed}</p>
              </div>
            </div>
            <div className="glow-panel rounded-xl p-6 border-l-4 border-accent flex items-center gap-4 transform hover:scale-105 transition-transform cursor-default">
              <div className="p-3 bg-accent/20 rounded-full shadow-[0_0_15px_rgba(102,252,241,0.5)]">
                <BarChart2 className="text-accent w-6 h-6" />
              </div>
              <div>
                <p className="text-gray-400 text-xs tracking-widest uppercase font-medium">Positive Hits</p>
                <p className="text-3xl font-bold text-white text-shadow-glow">{data.stats?.positive || 0}</p>
              </div>
            </div>
            <div className="glow-panel rounded-xl p-6 border-l-4 border-rose-500 flex items-center gap-4 transform hover:scale-105 transition-transform cursor-default">
              <div className="p-3 bg-rose-500/20 rounded-full shadow-[0_0_15px_rgba(244,63,94,0.5)]">
                <AlertCircle className="text-rose-400 w-6 h-6" />
              </div>
              <div>
                <p className="text-gray-400 text-xs tracking-widest uppercase font-medium">Negative Hits</p>
                <p className="text-3xl font-bold text-white text-shadow-glow">{data.stats?.negative || 0}</p>
              </div>
            </div>
          </div>

          {/* Charts */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="glow-panel rounded-xl p-8 flex flex-col justify-center items-center">
              <h3 className="text-sm tracking-widest font-bold mb-6 text-secondary uppercase w-full text-center border-b border-secondary/20 pb-2">Sentiment Polarity Matrix</h3>
              <SentimentPieChart stats={data.stats} />
            </div>
            <div className="glow-panel rounded-xl p-8 flex flex-col justify-center items-center">
              <h3 className="text-sm tracking-widest font-bold mb-6 text-secondary uppercase w-full text-center border-b border-secondary/20 pb-2">Chronological Sentiment Flux</h3>
              <TimeSeriesChart data={data.time_series} />
            </div>
          </div>

          {/* Data Table */}
          <div className="glow-panel rounded-xl overflow-hidden mt-8 border border-secondary/20">
            <div className="p-5 border-b border-secondary/20 bg-secondary/5">
              <h3 className="text-sm tracking-widest font-bold text-secondary uppercase">Analyzed Neural Datastream</h3>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-sm text-left text-gray-300">
                <thead className="text-xs uppercase bg-black/40 text-secondary tracking-widest border-b border-primary/30">
                  <tr>
                    <th className="px-6 py-4">Timestamp</th>
                    <th className="px-6 py-4">Node ID</th>
                    <th className="px-6 py-4 min-w-[300px]">Content Payload</th>
                    <th className="px-6 py-4">Polarity</th>
                    <th className="px-6 py-4">Confidence</th>
                  </tr>
                </thead>
                <tbody>
                  {data.results?.slice(0, 50).map((row, i) => (
                    <tr key={i} className="border-b border-gray-800/50 hover:bg-white/5 transition-colors">
                      <td className="px-6 py-4 whitespace-nowrap text-xs text-gray-500 font-mono">{row.date}</td>
                      <td className="px-6 py-4 text-xs font-mono text-primary">{row.user}</td>
                      <td className="px-6 py-4 max-w-lg truncate" title={row.text}>{row.text}</td>
                      <td className="px-6 py-4">
                        <span className={`px-3 py-1 rounded border text-xs tracking-widest uppercase font-bold
                          ${row.prediction === 'positive' 
                            ? 'border-accent text-accent bg-accent/10 shadow-[0_0_10px_rgba(102,252,241,0.3)]' 
                            : 'border-rose-500 text-rose-500 bg-rose-500/10 shadow-[0_0_10px_rgba(244,63,94,0.3)]'}`}>
                          {row.prediction}
                        </span>
                      </td>
                      <td className="px-6 py-4 font-mono text-secondary">
                        {(row.confidence * 100).toFixed(1)}%
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
