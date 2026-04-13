import React, { useEffect, useRef } from 'react';
import Chart from 'chart.js/auto';
import { WordCloudController, WordElement } from 'chartjs-chart-wordcloud';

Chart.register(WordCloudController, WordElement);

export default function WordCloudChart({ data }) {
  const chartRef = useRef(null);
  const chartInstance = useRef(null);

  useEffect(() => {
    if (!chartRef.current || !data || data.length === 0) return;

    if (chartInstance.current) {
      chartInstance.current.destroy();
    }

    const labels = data.map(d => d.text);
    const values = data.map(d => d.value);

    chartInstance.current = new Chart(chartRef.current, {
      type: 'wordCloud',
      data: {
        labels: labels,
        datasets: [
          {
            label: 'Word Frequencies',
            data: values,
            color: (ctx) => {
              const val = ctx.raw || 1;
              if (val > 50) return '#3b82f6';
              if (val > 20) return '#10b981';
              return '#64748b';
            },
          },
        ],
      },
      options: {
        responsive: true,
        plugins: {
          legend: {
            display: false,
          },
          tooltip: {
            displayColors: false,
          }
        },
      },
    });

    return () => {
      if (chartInstance.current) {
        chartInstance.current.destroy();
      }
    };
  }, [data]);

  if (!data || data.length === 0) {
    return <div className="text-gray-500 text-center py-10">No word frequency data available.</div>;
  }

  return (
    <div className="w-full h-72">
      <canvas ref={chartRef}></canvas>
    </div>
  );
}
