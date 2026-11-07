





/** Interface for CARROT JS models */
export declare class CARROT_Model {
    /** Process a (potentially large) image file, returning a mask 
     *  that the user might want to modify and still needs to be postprocessed. */
    process_image(
        image:              File, 
        px_per_mm:          number,
        progress_callback?: (status:{i:number, n:number}) => Promise<void>|void
    ): Promise<CARROT_Output|Error>

    static readonly meta:CARROT_Meta

    private constructor()
}


export type CARROT_Output = {
    mask: {
        data: Uint8Array;
        size: {
            width:  number
            height: number
        }
    }
}


export type CARROT_Meta = {
    modeltype: 'carrot-cells'|'carrot-treerings',
    // training date
    // model version
    // training dataset
    // px-per-mm
    // modality
}


/** Factory function to create a new model instance */
export declare function initialize(): Promise<CARROT_Model|Error>;
