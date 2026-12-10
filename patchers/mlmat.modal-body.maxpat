{
 "patcher": {
  "fileversion": 1,
  "appversion": {
   "major": 9,
   "minor": 2,
   "revision": 1,
   "architecture": "x64",
   "modernui": 1
  },
  "classnamespace": "box",
  "rect": [
   100.0,
   100.0,
   1100.0,
   800.0
  ],
  "bottomtoolbarpinned": 1,
  "description": "mlmat.modal body coupling test",
  "digest": "A string driving a plate body.",
  "autosave": 0,
  "boxes": [
   {
    "box": {
     "maxclass": "button",
     "id": "obj-bang",
     "patching_rect": [
      40,
      60,
      24,
      24
     ],
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      "bang"
     ],
     "parameter_enable": 0
    }
   },
   {
    "box": {
     "maxclass": "newobj",
     "id": "obj-dec1",
     "patching_rect": [
      40,
      100,
      560,
      22
     ],
     "text": "mlmat.modal_decompose @structure string @length 0.65 @tension 300 @density 7850 @area 0.785 @count 24 @damping 0.2 @dampbeta 0.5",
     "numinlets": 1,
     "numoutlets": 3,
     "outlettype": [
      "jit_matrix",
      "jit_matrix",
      ""
     ]
    }
   },
   {
    "box": {
     "maxclass": "newobj",
     "id": "obj-modal1",
     "patching_rect": [
      40,
      160,
      560,
      22
     ],
     "text": "mlmat.modal~ 1",
     "numinlets": 3,
     "numoutlets": 2,
     "outlettype": [
      "signal",
      "signal"
     ]
    }
   },
   {
    "box": {
     "maxclass": "newobj",
     "id": "obj-dec2",
     "patching_rect": [
      40,
      340,
      560,
      22
     ],
     "text": "mlmat.modal_decompose @structure plate @width 0.35 @height 0.25 @thickness 0.004 @nx 10 @ny 7 @count 24 @damping 3 @dampbeta 2",
     "numinlets": 1,
     "numoutlets": 3,
     "outlettype": [
      "jit_matrix",
      "jit_matrix",
      ""
     ]
    }
   },
   {
    "box": {
     "maxclass": "newobj",
     "id": "obj-modal2",
     "patching_rect": [
      40,
      400,
      560,
      22
     ],
     "text": "mlmat.modal~ @strikepos 0.5 0.85 @gain 300",
     "numinlets": 3,
     "numoutlets": 2,
     "outlettype": [
      "signal",
      "signal"
     ]
    }
   },
   {
    "box": {
     "maxclass": "newobj",
     "id": "obj-couple",
     "patching_rect": [
      300,
      470,
      60,
      22
     ],
     "text": "*~ 0.02",
     "numinlets": 2,
     "numoutlets": 1,
     "outlettype": [
      "signal"
     ]
    }
   },
   {
    "box": {
     "maxclass": "slider",
     "id": "obj-s-couple",
     "patching_rect": [
      300,
      510,
      140,
      24
     ],
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      "float"
     ],
     "floatoutput": 1,
     "size": 0.1
    }
   },
   {
    "box": {
     "maxclass": "newobj",
     "id": "obj-gain1",
     "patching_rect": [
      640,
      470,
      70,
      22
     ],
     "text": "gain~",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      "signal"
     ]
    }
   },
   {
    "box": {
     "maxclass": "newobj",
     "id": "obj-gain2",
     "patching_rect": [
      640,
      540,
      70,
      22
     ],
     "text": "gain~",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      "signal"
     ]
    }
   },
   {
    "box": {
     "maxclass": "newobj",
     "id": "obj-dac",
     "patching_rect": [
      760,
      620,
      60,
      22
     ],
     "text": "ezdac~",
     "numinlets": 2,
     "numoutlets": 0,
     "outlettype": []
    }
   },
   {
    "box": {
     "maxclass": "button",
     "id": "obj-p0",
     "patching_rect": [
      40,
      240,
      24,
      24
     ],
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      "bang"
     ],
     "parameter_enable": 0
    }
   },
   {
    "box": {
     "maxclass": "message",
     "id": "obj-pluck0",
     "patching_rect": [
      76,
      240,
      150,
      22
     ],
     "text": "pluck 0.66 0.8",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      ""
     ]
    }
   },
   {
    "box": {
     "maxclass": "comment",
     "id": "obj-l-couple",
     "patching_rect": [
      300,
      492,
      140,
      15
     ],
     "text": "bridge coupling",
     "numinlets": 1,
     "numoutlets": 0
    }
   },
   {
    "box": {
     "maxclass": "comment",
     "id": "obj-l-g1",
     "patching_rect": [
      640,
      452,
      70,
      15
     ],
     "text": "string",
     "numinlets": 1,
     "numoutlets": 0
    }
   },
   {
    "box": {
     "maxclass": "comment",
     "id": "obj-l-g2",
     "patching_rect": [
      640,
      522,
      70,
      15
     ],
     "text": "body",
     "numinlets": 1,
     "numoutlets": 0
    }
   },
   {
    "box": {
     "maxclass": "comment",
     "id": "obj-lbl",
     "patching_rect": [
      40,
      20,
      740,
      72
     ],
     "text": "Body coupling: the string's bridge pickup drives a wood-damped plate body through its force inlet -- the string gains the body's resonances. The coupling slider is the bridge coefficient; the body's strike position is where the bridge sits. For true bidirectional coupling, add the back-path (body pickup -> another *~ -> the string's force inlet) and keep the loop gain below 1.",
     "numinlets": 1,
     "numoutlets": 0
    }
   },
   {
    "box": {
     "id": "obj-pickmigrate-lb",
     "maxclass": "newobj",
     "numinlets": 1,
     "numoutlets": 1,
     "patching_rect": [
      40.0,
      20.0,
      60.0,
      22.0
     ],
     "outlettype": [
      "bang"
     ],
     "text": "loadbang"
    }
   },
   {
    "box": {
     "id": "obj-pickmigrate-state",
     "maxclass": "message",
     "numinlets": 1,
     "numoutlets": 1,
     "patching_rect": [
      520.0,
      20.0,
      400.0,
      22.0
     ],
     "outlettype": [
      ""
     ],
     "text": "pickup 1 pos 0.03 0.5"
    }
   },
   {
    "box": {
     "id": "obj-pickmigrate-state",
     "maxclass": "message",
     "numinlets": 1,
     "numoutlets": 1,
     "patching_rect": [
      520.0,
      20.0,
      400.0,
      22.0
     ],
     "outlettype": [
      ""
     ],
     "text": "pickup 1 pos 0.3 0.3"
    }
   }
  ],
  "lines": [
   {
    "patchline": {
     "source": [
      "obj-bang",
      0
     ],
     "destination": [
      "obj-dec1",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-bang",
      0
     ],
     "destination": [
      "obj-dec2",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-dec1",
      1
     ],
     "destination": [
      "obj-modal1",
      2
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-dec1",
      0
     ],
     "destination": [
      "obj-modal1",
      1
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-dec2",
      1
     ],
     "destination": [
      "obj-modal2",
      2
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-dec2",
      0
     ],
     "destination": [
      "obj-modal2",
      1
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-p0",
      0
     ],
     "destination": [
      "obj-pluck0",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-pluck0",
      0
     ],
     "destination": [
      "obj-modal1",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-modal1",
      0
     ],
     "destination": [
      "obj-couple",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-s-couple",
      0
     ],
     "destination": [
      "obj-couple",
      1
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-couple",
      0
     ],
     "destination": [
      "obj-modal2",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-modal1",
      0
     ],
     "destination": [
      "obj-gain1",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-modal2",
      0
     ],
     "destination": [
      "obj-gain2",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-gain1",
      0
     ],
     "destination": [
      "obj-dac",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-gain1",
      0
     ],
     "destination": [
      "obj-dac",
      1
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-gain2",
      0
     ],
     "destination": [
      "obj-dac",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-gain2",
      0
     ],
     "destination": [
      "obj-dac",
      1
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-pickmigrate-state",
      0
     ],
     "source": [
      "obj-pickmigrate-lb",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-modal1",
      0
     ],
     "source": [
      "obj-pickmigrate-state",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-pickmigrate-state",
      0
     ],
     "source": [
      "obj-pickmigrate-lb",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-modal2",
      0
     ],
     "source": [
      "obj-pickmigrate-state",
      0
     ]
    }
   }
  ]
 }
}