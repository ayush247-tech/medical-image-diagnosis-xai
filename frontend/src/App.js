import React, { useState } from 'react';
import axios from 'axios';

function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [results, setResults] = useState(null);
  const [loading, setLoading] = useState(false);

  const handleFileChange = (e) => {
    const selectedFile = e.target.files[0];
    setFile(selectedFile);
    setPreview(URL.createObjectURL(selectedFile));
    setResults(null);
  };

  const handleAnalyze = async () => {
    if (!file) return;
    setLoading(true);

    const formData = new FormData();
    formData.append("file", file);

    try {
      const response = await axios.post("http://127.0.0.1:8000/predict", formData);
      setResults(response.data);
    } catch (error) {
      console.error("Error connecting to API", error);
      alert("Failed to connect to the AI Server. Is your Python backend running?");
    }
    setLoading(false);
  };

  return (
    <div className="min-h-screen bg-slate-900 text-white p-8 font-sans">
      <div className="max-w-6xl mx-auto">

        <header className="mb-10 text-center">
          <h1 className="text-4xl font-bold text-teal-400 mb-2">Medical Image Diagnosis Platform</h1>
          <p className="text-slate-400">Powered by DenseNet121 & Explainable AI (Grad-CAM)</p>
        </header>

        <div className="bg-slate-800 rounded-xl p-6 shadow-lg mb-8 text-center border border-slate-700">
          <input
            type="file"
            accept="image/*"
            onChange={handleFileChange}
            className="block w-full text-sm text-slate-300 file:mr-4 file:py-3 file:px-6 file:rounded-full file:border-0 file:text-sm file:font-semibold file:bg-teal-500 file:text-white hover:file:bg-teal-400 cursor-pointer mb-4"
          />
          <button
            onClick={handleAnalyze}
            disabled={!file || loading}
            className={`px-8 py-3 rounded-full font-bold text-lg transition-all ${
              !file || loading ? 'bg-slate-600 text-slate-400 cursor-not-allowed' : 'bg-teal-500 hover:bg-teal-400 text-white shadow-[0_0_15px_rgba(20,184,166,0.5)]'
            }`}
          >
            {loading ? "Analyzing Scan..." : "Analyze X-Ray"}
          </button>
        </div>

        {results && (
          <div className="grid grid-cols-1 md:grid-cols-3 gap-8">

            <div className="bg-slate-800 rounded-xl p-4 border border-slate-700 flex flex-col items-center">
              <h2 className="text-xl font-semibold mb-4 text-slate-300">Original Scan</h2>
              <img src={preview} alt="Original" className="rounded-lg w-full object-contain max-h-80" />
            </div>

            <div className="bg-slate-800 rounded-xl p-4 border border-slate-700 flex flex-col items-center">
              <h2 className="text-xl font-semibold mb-4 text-teal-400">Grad-CAM Heatmap</h2>
              <img src={`data:image/png;base64,${results.heatmap_image}`} alt="Heatmap" className="rounded-lg w-full object-contain max-h-80" />
            </div>

            <div className="bg-slate-800 rounded-xl p-6 border border-slate-700">
              <h2 className="text-xl font-semibold mb-6 text-slate-300">Diagnosis Confidence</h2>
              <div className="space-y-4">
                {Object.entries(results.predictions).map(([disease, percentage]) => (
                  <div key={disease}>
                    <div className="flex justify-between mb-1">
                      <span className="font-medium">{disease}</span>
                      <span className="text-teal-400">{percentage}%</span>
                    </div>
                    <div className="w-full bg-slate-700 rounded-full h-2.5">
                      <div className="bg-teal-500 h-2.5 rounded-full" style={{ width: `${percentage}%` }}></div>
                    </div>
                  </div>
                ))}
              </div>
            </div>

          </div>
        )}

      </div>
    </div>
  );
}

export default App;