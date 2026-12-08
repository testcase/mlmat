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
  "description": "mlmat.modal bounce test",
  "digest": "A mass resting on a ringing string: the rattle.",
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
     "id": "obj-dec",
     "patching_rect": [
      40,
      100,
      560,
      22
     ],
     "text": "mlmat.modal_decompose @structure string @length 0.65 @tension 300 @density 7850 @area 0.785 @inertia 0.049 @count 24 @damping 0.2 @dampbeta 0.3",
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
     "id": "obj-modal",
     "patching_rect": [
      40,
      160,
      560,
      22
     ],
     "text": "mlmat.modal~ @pickpos 0.05 @gain 200 @ex1type bounce @ex1mass 2 @ex1stiff 200 @ex1damp 0.05 @ex1pos 0.28",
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
     "id": "obj-dac",
     "patching_rect": [
      500,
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
     "maxclass": "comment",
     "id": "obj-lbl",
     "patching_rect": [
      40,
      20,
      700,
      44
     ],
     "text": "A coin resting on a ringing wire -- the sitar jawari rattle. The bounce object sits on the string under gravity; a pluck throws the string up through it and the contact combs the ring into a rattle. Pluck amplitudes are physical (meters).",
     "numinlets": 1,
     "numoutlets": 0
    }
   },
   {
    "box": {
     "maxclass": "newobj",
     "id": "obj-gain",
     "patching_rect": [
      300,
      520,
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
     "maxclass": "button",
     "id": "obj-eb0",
     "patching_rect": [
      40,
      230,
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
     "id": "obj-em0",
     "patching_rect": [
      76,
      230,
      150,
      22
     ],
     "text": "pluck 0.66 0.003",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      ""
     ]
    }
   },
   {
    "box": {
     "maxclass": "button",
     "id": "obj-eb1",
     "patching_rect": [
      40,
      264,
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
     "id": "obj-em1",
     "patching_rect": [
      76,
      264,
      150,
      22
     ],
     "text": "pluck 0.66 0.01",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      ""
     ]
    }
   },
   {
    "box": {
     "maxclass": "slider",
     "id": "obj-s-ex1pos",
     "patching_rect": [
      300,
      230,
      160,
      24
     ],
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      "float"
     ],
     "floatoutput": 1,
     "size": 1.0
    }
   },
   {
    "box": {
     "maxclass": "message",
     "id": "obj-m-ex1pos",
     "patching_rect": [
      300,
      260,
      160,
      22
     ],
     "text": "ex1pos $1",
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
     "id": "obj-l-pos",
     "patching_rect": [
      300,
      210,
      160,
      15
     ],
     "text": "contact position",
     "numinlets": 1,
     "numoutlets": 0
    }
   },
   {
    "box": {
     "maxclass": "message",
     "id": "obj-pm-ex1mass0",
     "patching_rect": [
      500,
      230,
      130,
      22
     ],
     "text": "ex1mass 1",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      ""
     ]
    }
   },
   {
    "box": {
     "maxclass": "message",
     "id": "obj-pm-ex1mass1",
     "patching_rect": [
      500,
      260,
      130,
      22
     ],
     "text": "ex1mass 5",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      ""
     ]
    }
   },
   {
    "box": {
     "maxclass": "message",
     "id": "obj-pm-ex1mass2",
     "patching_rect": [
      500,
      290,
      130,
      22
     ],
     "text": "ex1mass 20",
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
     "id": "obj-l-mass",
     "patching_rect": [
      500,
      212,
      130,
      15
     ],
     "text": "coin mass (kg)",
     "numinlets": 1,
     "numoutlets": 0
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
      "obj-dec",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-dec",
      1
     ],
     "destination": [
      "obj-modal",
      2
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-dec",
      0
     ],
     "destination": [
      "obj-modal",
      1
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-modal",
      0
     ],
     "destination": [
      "obj-gain",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-gain",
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
      "obj-gain",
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
      "obj-eb0",
      0
     ],
     "destination": [
      "obj-em0",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-em0",
      0
     ],
     "destination": [
      "obj-modal",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-eb1",
      0
     ],
     "destination": [
      "obj-em1",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-em1",
      0
     ],
     "destination": [
      "obj-modal",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-s-ex1pos",
      0
     ],
     "destination": [
      "obj-m-ex1pos",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-m-ex1pos",
      0
     ],
     "destination": [
      "obj-modal",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-pm-ex1mass0",
      0
     ],
     "destination": [
      "obj-modal",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-pm-ex1mass1",
      0
     ],
     "destination": [
      "obj-modal",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-pm-ex1mass2",
      0
     ],
     "destination": [
      "obj-modal",
      0
     ]
    }
   }
  ]
 }
}