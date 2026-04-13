import React from 'react';
import { AreaChart, Area, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Legend } from 'recharts';

const CustomTooltip = ({ active, payload, label }) => {
  if (active && payload && payload.length) {
    return (
      <div className="bg-[#0b0c10]/95 border border-[#45a29e] p-4 rounded-md shadow-[0_0_20px_rgba(69,162,158,0.5)] backdrop-blur-md">
        <p className="text-xs font-mono text-[#c5c6c7] mb-3 border-b border-[#45a29e]/30 pb-2">{label}</p>
        
        {payload.map((entry, index) => (
          <div key={`item-${index}`} className="flex items-center gap-4 mb-1">
            <span style={{ color: entry.color }} className="uppercase text-[10px] tracking-widest font-bold">{entry.name}</span>
            <span style={{ color: entry.color }} className="font-bold ml-auto">{entry.value}</span>
          </div>
        ))}
      </div>
    );
  }
  return null;
};

export default function TimeSeriesChart({ data }) {
  if (!data || data.length === 0) {
    return <div className="text-gray-500 text-center py-10 uppercase tracking-widest text-xs">No temporal data</div>;
  }

  return (
    <div className="w-full h-80 pb-4">
      <ResponsiveContainer width="100%" height="100%">
        <AreaChart data={data} margin={{ top: 10, right: 30, left: 0, bottom: 0 }}>
          <defs>
            <linearGradient id="colorPos" x1="0" y1="0" x2="0" y2="1">
              <stop offset="5%" stopColor="#66fcf1" stopOpacity={0.8}/>
              <stop offset="95%" stopColor="#66fcf1" stopOpacity={0}/>
            </linearGradient>
            <linearGradient id="colorNeg" x1="0" y1="0" x2="0" y2="1">
              <stop offset="5%" stopColor="#f43f5e" stopOpacity={0.8}/>
              <stop offset="95%" stopColor="#f43f5e" stopOpacity={0}/>
            </linearGradient>
          </defs>
          <XAxis dataKey="date_str" tick={{fill: '#45a29e', fontSize: 11, fontFamily: 'monospace'}}
                 axisLine={{stroke: '#1f2833'}} tickLine={{stroke: '#1f2833'}} tickMargin={15} />
          <YAxis tick={{fill: '#45a29e', fontSize: 11, fontFamily: 'monospace'}} 
                 axisLine={{stroke: '#1f2833'}} tickLine={{stroke: '#1f2833'}} />
          <CartesianGrid strokeDasharray="3 3" stroke="#1f2833" vertical={false} />
          
          <Tooltip content={<CustomTooltip />} cursor={{ stroke: '#66fcf1', strokeWidth: 1, strokeDasharray: '5 5' }} />
          <Legend 
            verticalAlign="top" 
            height={36} 
            iconType="diamond"
            formatter={(value) => <span className="text-[#c5c6c7] text-xs font-bold tracking-widest uppercase ml-1">{value}</span>}
          />
          <Area type="monotone" dataKey="positive" stroke="#66fcf1" strokeWidth={3} fillOpacity={1} fill="url(#colorPos)" 
                activeDot={{ r: 6, fill: "#66fcf1", stroke: "#fff", strokeWidth: 2, filter: "drop-shadow(0px 0px 5px #66fcf1)" }} />
          <Area type="monotone" dataKey="negative" stroke="#f43f5e" strokeWidth={3} fillOpacity={1} fill="url(#colorNeg)" 
                activeDot={{ r: 6, fill: "#f43f5e", stroke: "#fff", strokeWidth: 2, filter: "drop-shadow(0px 0px 5px #f43f5e)" }} />
        </AreaChart>
      </ResponsiveContainer>
    </div>
  );
}
