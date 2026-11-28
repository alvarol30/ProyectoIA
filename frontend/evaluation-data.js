// ResNet50: matriz de confusión PlantVillage y docs/resultados/plantdoc.csv.
// MobileNetV2: evaluación de Bengala y predicciones de la misma muestra.
const modelEvaluation = {
    "Apple": {
        "correct": 118,
        "total": 118,
        "conditions": [
            {
                "id": "Apple_scab",
                "label": "Roña del manzano",
                "count": 30,
                "total": 30
            },
            {
                "id": "Black_rot",
                "label": "Podredumbre negra",
                "count": 30,
                "total": 30
            },
            {
                "id": "Cedar_apple_rust",
                "label": "Roya del cedro y del manzano",
                "count": 28,
                "total": 28
            },
            {
                "id": "healthy",
                "label": "Hoja sana",
                "count": 30,
                "total": 30
            }
        ],
        "field": {
            "count": 2,
            "total": 10
        }
    },
    "Corn_(maize)": {
        "correct": 115,
        "total": 120,
        "conditions": [
            {
                "id": "Cercospora_leaf_spot Gray_leaf_spot",
                "label": "Mancha gris por Cercospora",
                "count": 26,
                "total": 30
            },
            {
                "id": "Common_rust_",
                "label": "Roya común",
                "count": 30,
                "total": 30
            },
            {
                "id": "Northern_Leaf_Blight",
                "label": "Tizón norteño de la hoja",
                "count": 29,
                "total": 30
            },
            {
                "id": "healthy",
                "label": "Hoja sana",
                "count": 30,
                "total": 30
            }
        ],
        "field": {
            "count": 8,
            "total": 26
        }
    },
    "Pepper,_bell": {
        "correct": 60,
        "total": 60,
        "conditions": [
            {
                "id": "Bacterial_spot",
                "label": "Mancha bacteriana",
                "count": 30,
                "total": 30
            },
            {
                "id": "healthy",
                "label": "Hoja sana",
                "count": 30,
                "total": 30
            }
        ],
        "field": {
            "count": 4,
            "total": 9
        }
    },
    "Tomato": {
        "correct": 263,
        "total": 300,
        "conditions": [
            {
                "id": "Bacterial_spot",
                "label": "Mancha bacteriana",
                "count": 23,
                "total": 30
            },
            {
                "id": "Early_blight",
                "label": "Tizón temprano",
                "count": 21,
                "total": 30
            },
            {
                "id": "Late_blight",
                "label": "Tizón tardío",
                "count": 27,
                "total": 30
            },
            {
                "id": "Leaf_Mold",
                "label": "Moho de la hoja",
                "count": 27,
                "total": 30
            },
            {
                "id": "Septoria_leaf_spot",
                "label": "Mancha foliar por Septoria",
                "count": 27,
                "total": 30
            },
            {
                "id": "Spider_mites Two-spotted_spider_mite",
                "label": "Ácaro de dos manchas",
                "count": 28,
                "total": 30
            },
            {
                "id": "Target_Spot",
                "label": "Mancha en diana",
                "count": 22,
                "total": 30
            },
            {
                "id": "Tomato_Yellow_Leaf_Curl_Virus",
                "label": "Virus del rizado amarillo de la hoja del tomate",
                "count": 28,
                "total": 30
            },
            {
                "id": "Tomato_mosaic_virus",
                "label": "Virus del mosaico del tomate",
                "count": 30,
                "total": 30
            },
            {
                "id": "healthy",
                "label": "Hoja sana",
                "count": 30,
                "total": 30
            }
        ],
        "field": {
            "count": 12,
            "total": 61
        }
    },
    "Potato": {
        "conclusive": 191,
        "total": 240,
        "symptomatic": 160,
        "healthy": 80,
        "alertsOnHealthy": 8,
        "alertsOnSymptoms": 143
    }
};
