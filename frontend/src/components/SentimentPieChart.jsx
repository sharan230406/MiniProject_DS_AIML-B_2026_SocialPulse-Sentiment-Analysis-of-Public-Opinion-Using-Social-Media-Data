import React from 'react';
import { PieChart, Pie, Cell, Tooltip, ResponsiveContainer, Legend } from 'recharts';

const COLORS = {
  positive: '#66fcf1', // cyan glowing
  negative: '#f43f5e', // red glowing
  neutral: '#45a29e'   // dark cyan
};

const CustomTooltip = ({ active, payload }) => {
  if (active && payload && payload.length) {
    return (
      <div className="bg-[#0b0c10]/90 border border-[#66fcf1] p-3 rounded-md shadow-[0_0_15px_rgba(102,252,241,0.5)] backdrop-blur-md">
        <p className="text-xs uppercase tracking-widest text-[#c5c6c7] mb-1">{`POLARITY: ${payload[0].name}`}</p>
        <p className="text-lg font-bold" style={{ color: payload[0].payload.fill }}>
          {`${payload[0].value} HITS`}
        </p>
      </div>
    );
  }
  return null;
};

export default function SentimentPieChart({ stats }) {
  if (!stats || Object.keys(stats).length === 0) {
    return <div className="text-gray-500 text-center py-10 uppercase tracking-widest text-xs">No neural data</div>;
  }

  const data = Object.keys(stats).map((key) => ({
    name: key.toUpperCase(),
    sentiment: key,
    value: stats[key]
  }));

  return (
    <div className="w-full h-80">
      <ResponsiveContainer width="100%" height="100%">
        <PieChart>
          <Pie
            data={data}
            cx="50%"
            cy="50%"
            innerRadius={80}
            outerRadius={100}
            paddingAngle={8}
            dataKey="value"
            stroke="none"
          >
            {data.map((entry, index) => (
              <Cell 
                key={`cell-${index}`} 
                fill={COLORS[entry.sentiment] || COLORS.neutral} 
                style={{ filter: `drop-shadow(0 0 8px ${COLORS[entry.sentiment] || COLORS.neutral})` }}
              />
            ))}
          </Pie>
          <Tooltip content={<CustomTooltip />} />
          <Legend 
            verticalAlign="bottom" 
            height={36} 
            iconType="circle"
            formatter={(value) => <span className="text-[#c5c6c7] text-xs font-bold tracking-widest uppercase ml-2">{value}</span>}
          />
        </PieChart>
      </ResponsiveContainer>
    </div>
  );
}
