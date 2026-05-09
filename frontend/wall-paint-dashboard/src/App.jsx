import { BarChart3 } from "lucide-react";

export default function WallPaintEstimatorDashboard() {
  const results = {
    iou: 0.4527,
    dice: 0.5359,
    precision: 0.6063,
    recall: 0.5187,
    pixelAccuracy: 0.9021,
    fps: 11.1,
    totalTime: 0.0901,
    areaSqft: 72.65,
    paintLitres: 0.73,
    estimatedCost: 2145.6,
  };

  const imagePaths = {
    input: "/outputs/results/input_image.png",
    wall: "/outputs/results/wall_mask.png",
    object: "/outputs/results/object_mask.png",
    depth: "/outputs/results/depth_map.png",
    paintable: "/outputs/results/paintable_mask.png",
    overlay: "/outputs/results/final_overlay.png",
  };

  const cards = [
    {
      title: "IoU Score",
      value: results.iou,
    },
    {
      title: "Dice Score",
      value: results.dice,
    },
    {
      title: "Precision",
      value: results.precision,
    },
    {
      title: "Recall",
      value: results.recall,
    },
    {
      title: "Pixel Accuracy",
      value: results.pixelAccuracy,
    },
    {
      title: "FPS",
      value: results.fps,
    },
    {
      title: "Pipeline Time (sec)",
      value: results.totalTime,
    },
    {
      title: "Estimated Area (sq.ft)",
      value: results.areaSqft,
    },
    {
      title: "Paint Required (L)",
      value: results.paintLitres,
    },
    {
      title: "Estimated Cost (₹)",
      value: results.estimatedCost,
    },
  ];

  const visualizations = [
    {
      title: "Input Image",
      src: imagePaths.input,
    },
    {
      title: "Wall Segmentation",
      src: imagePaths.wall,
    },
    {
      title: "Object Removal Mask",
      src: imagePaths.object,
    },
    {
      title: "Depth Estimation",
      src: imagePaths.depth,
    },
    {
      title: "Paintable Area",
      src: imagePaths.paintable,
    },
    {
      title: "Final Overlay",
      src: imagePaths.overlay,
    },
  ];

  const costData = [
    {
      label: "Paint",
      value: 387.47,
    },
    {
      label: "Primer",
      value: 159.83,
    },
    {
      label: "Putty",
      value: 508.55,
    },
    {
      label: "Labour",
      value: 1089.75,
    },
  ];

  return (
    <div className="min-h-screen bg-gray-100 p-6">
      <div className="max-w-7xl mx-auto">

        {/* HEADER */}
        <div className="mb-10">
          <h1 className="text-5xl font-bold text-gray-900 mb-4">
            Smart Wall Paint Estimator
          </h1>

          <p className="text-gray-600 text-lg max-w-4xl">
            AI-Based Wall Paint Estimation using Computer Vision,
            Deep Learning, Object Detection and Depth Estimation
          </p>
        </div>

        {/* METRIC CARDS */}
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-5 gap-4 mb-12">
          {cards.map((card, index) => (
            <div
              key={index}
              className="bg-white rounded-2xl shadow-md p-5"
            >
              <h2 className="text-sm text-gray-500 mb-2">
                {card.title}
              </h2>

              <p className="text-2xl font-bold text-gray-900">
                {card.value}
              </p>
            </div>
          ))}
        </div>

        {/* VISUALIZATION TITLE */}
        <div className="mb-6">
          <h2 className="text-3xl font-bold text-gray-900">
            Pipeline Visualizations
          </h2>
        </div>

        {/* VISUALIZATION GRID */}
        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-6">
          {visualizations.map((item, index) => (
            <div
              key={index}
              className="bg-white rounded-2xl shadow-md overflow-hidden"
            >
              <div className="p-4 border-b border-gray-200">
                <h3 className="text-lg font-semibold text-gray-800">
                  {item.title}
                </h3>
              </div>

              <div className="p-4">
                <img
                  src={item.src}
                  alt={item.title}
                  className="w-full h-72 object-contain rounded-xl bg-gray-50"
                />
              </div>
            </div>
          ))}
        </div>

        {/* METRICS + COST */}
        <div className="mt-10 grid grid-cols-1 lg:grid-cols-2 gap-6">

          {/* ACCURACY */}
          <div className="bg-white rounded-2xl shadow-md p-6">
            <div className="flex items-center gap-3 mb-5">
              <BarChart3 className="w-6 h-6 text-blue-600" />

              <h2 className="text-2xl font-bold text-gray-900">
                Accuracy Metrics
              </h2>
            </div>

            <div className="space-y-5">
              {[
                {
                  label: "IoU Score",
                  value: results.iou,
                },
                {
                  label: "Dice Score",
                  value: results.dice,
                },
                {
                  label: "Precision",
                  value: results.precision,
                },
                {
                  label: "Recall",
                  value: results.recall,
                },
                {
                  label: "Pixel Accuracy",
                  value: results.pixelAccuracy,
                },
              ].map((metric, index) => (
                <div key={index}>
                  <div className="flex justify-between mb-1">
                    <span className="text-sm font-medium text-gray-700">
                      {metric.label}
                    </span>

                    <span className="text-sm font-semibold text-gray-900">
                      {(metric.value * 100).toFixed(1)}%
                    </span>
                  </div>

                  <div className="w-full bg-gray-200 rounded-full h-3 overflow-hidden">
                    <div
                      className="bg-blue-600 h-3 rounded-full transition-all duration-700"
                      style={{
                        width: `${metric.value * 100}%`,
                      }}
                    />
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* COST BREAKDOWN */}
          <div className="bg-white rounded-2xl shadow-md p-6">
            <h2 className="text-2xl font-bold text-gray-900 mb-5">
              Cost Breakdown
            </h2>

            <div className="space-y-4">
              {costData.map((item, index) => (
                <div key={index}>
                  <div className="flex justify-between mb-1">
                    <span className="text-gray-700 font-medium">
                      {item.label}
                    </span>

                    <span className="font-semibold text-gray-900">
                      ₹{item.value}
                    </span>
                  </div>

                  <div className="w-full bg-gray-200 rounded-full h-4 overflow-hidden">
                    <div
                      className="bg-green-500 h-4 rounded-full"
                      style={{
                        width: `${(item.value / 2145.6) * 100}%`,
                      }}
                    />
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>

        {/* PROJECT SUMMARY */}
        <div className="mt-10 bg-white rounded-2xl shadow-md p-6">
          <h2 className="text-2xl font-bold text-gray-900 mb-4">
            Project Summary
          </h2>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-6 text-gray-700">
            <div>
              <ul className="space-y-2">
                <li>✅ Wall Segmentation using U-Net</li>
                <li>✅ YOLOv8 Object Detection</li>
                <li>✅ MiDaS Depth Estimation</li>
                <li>✅ OCR-Based A4 Scaling</li>
                <li>✅ Paintable Area Estimation</li>
              </ul>
            </div>

            <div>
              <ul className="space-y-2">
                <li>✅ Paint Quantity Estimation</li>
                <li>✅ Cost Estimation Engine</li>
                <li>✅ Performance Benchmarking</li>
                <li>✅ Segmentation Evaluation</li>
                <li>✅ Result Visualization Pipeline</li>
              </ul>
            </div>
          </div>
        </div>

      </div>
    </div>
  );
} 