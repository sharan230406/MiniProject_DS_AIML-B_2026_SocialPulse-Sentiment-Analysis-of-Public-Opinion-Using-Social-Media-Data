import React, { useState, useEffect } from 'react';
import Dashboard from './components/Dashboard';
import ThemeToggle from './components/ThemeToggle';
import { Sparkles } from 'lucide-react';

function App() {
  const [isDark, setIsDark] = useState(false);

  useEffect(() => {
    if (window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches) {
      setIsDark(true);
    }
  }, []);

  useEffect(() => {
    if (isDark) {
      document.documentElement.classList.add('dark');
    } else {
      document.documentElement.classList.remove('dark');
    }
  }, [isDark]);

  return (
    <div className="min-h-screen transition-colors duration-200 antialiased p-4 md:p-8">
      <header className="max-w-7xl mx-auto flex items-center justify-between mb-8 pb-4 border-b border-gray-200 dark:border-gray-800">
        <div className="flex items-center gap-3">
          <div className="p-2 bg-gradient-to-tr from-primary to-accent rounded-lg text-white">
            <Sparkles className="w-6 h-6" />
          </div>
          <div>
            <h1 className="text-2xl font-bold bg-clip-text text-transparent bg-gradient-to-r from-primary to-accent">
              SentimentMatrix
            </h1>
            <p className="text-xs text-gray-500 font-medium">NLP Visualization Dashboard</p>
          </div>
        </div>
        <ThemeToggle isDark={isDark} toggleTheme={() => setIsDark(!isDark)} />
      </header>

      <main>
        <Dashboard />
      </main>
      
      <footer className="max-w-7xl mx-auto mt-12 py-6 text-center text-sm text-gray-500 border-t border-gray-200 dark:border-gray-800">
        Integrating with existing Project/datascience codebase &copy; {new Date().getFullYear()}
      </footer>
    </div>
  );
}

export default App;
