// websocket.js
document.addEventListener("DOMContentLoaded", () => {
    const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${protocol}//${window.location.host}/api/ws/notifications`;
    
    let ws;
    let reconnectAttempts = 0;

    function connect() {
        ws = new WebSocket(wsUrl);

        ws.onopen = () => {
            console.log("WebSocket connected to notifications channel.");
            reconnectAttempts = 0;
        };

        ws.onmessage = (event) => {
            try {
                const data = JSON.parse(event.data);
                if (data.type === "DRIFT_UPDATE") {
                    console.log("Drift Update Received:", data.payload);
                    showToast("Drift Event Detected! Model retraining initiated.", "warning");
                }
            } catch (err) {
                console.error("Error parsing WebSocket message:", err);
            }
        };

        ws.onclose = () => {
            console.log("WebSocket disconnected. Reconnecting...");
            setTimeout(() => {
                reconnectAttempts++;
                connect();
            }, Math.min(1000 * reconnectAttempts, 10000));
        };
        
        ws.onerror = (err) => {
            console.error("WebSocket error:", err);
            ws.close();
        };
    }

    connect();

    function showToast(message, type = "info") {
        const toast = document.createElement("div");
        toast.className = `toast toast-${type}`;
        toast.style.position = "fixed";
        toast.style.bottom = "20px";
        toast.style.right = "20px";
        toast.style.backgroundColor = type === "warning" ? "#ffcc00" : "#333";
        toast.style.color = type === "warning" ? "#000" : "#fff";
        toast.style.padding = "10px 20px";
        toast.style.borderRadius = "5px";
        toast.style.zIndex = "9999";
        toast.innerText = message;

        document.body.appendChild(toast);
        setTimeout(() => toast.remove(), 5000);
    }
});
